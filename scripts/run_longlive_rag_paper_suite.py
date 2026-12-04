#!/usr/bin/env python3
"""Materialize, audit, and run the LongLive-RAG paper reproduction matrix.

The suite manifest is intentionally JSON so the full experiment inventory and
readiness audit work before the heavyweight inference environment is active.
OmegaConf is imported only when YAML configs are materialized.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_MANIFEST = Path(
    "configs/paper_reproduction/longlive_rag_full_suite.json"
)
RUN_CONTRACT_NAME = "job_run_contract.json"
RUN_CONTRACT_SCHEMA_VERSION = 1
INFERENCE_SOURCE_PATHS = (
    "inference.py",
    "ae",
    "kv_cache",
    "pipeline",
    "rebuttal",
    "rebuttal/performance/further_e2e_measured_20261026.json",
    "rebuttal/performance/selected_b3_profile.json",
    "utils",
    "wan",
)
RUNTIME_PACKAGE_NAMES = (
    "accelerate",
    "diffusers",
    "flash-attn",
    "omegaconf",
    "peft",
    "torch",
    "torchvision",
    "transformers",
    "triton",
    "xformers",
)
_FILE_IDENTITY_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}
_DIRECTORY_IDENTITY_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
VIDEO_FILENAME_RE = re.compile(r"^rank\d+-(\d+)-\d+_[^/]+\.mp4$")


@dataclass(frozen=True)
class Job:
    job_id: str
    matrix_id: str
    backbone_id: str
    method_id: str
    duration_id: str
    rank_group: str | None
    num_output_frames: int
    expected_pixel_frames: int
    expected_videos: int
    template: str
    adapter: str
    readiness: str
    blockers: tuple[str, ...]
    output_dir: str
    config_path: str
    log_path: str


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def acquire_suite_lock(output_root: Path) -> Any:
    import fcntl

    path = output_root / "paper_suite.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"another paper suite holds {path}") from exc
    os.set_inheritable(handle.fileno(), True)
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"pid": os.getpid(), "acquired_at_unix": time.time()}) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def index_by_id(rows: Sequence[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row.get("id", ""))
        if not row_id:
            raise ValueError(f"{label} entry is missing id: {row}")
        if row_id in indexed:
            raise ValueError(f"duplicate {label} id: {row_id}")
        indexed[row_id] = row
    return indexed


def expected_pixel_frames(num_latent_frames: int, temporal_stride: int) -> int:
    if num_latent_frames <= 0:
        raise ValueError("num_latent_frames must be positive")
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    return (num_latent_frames - 1) * temporal_stride + 1


def validate_prompt_file(path: Path, expected_count: int) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"prompt file is missing: {path}")
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [line for line in prompts if line]
    if len(prompts) != expected_count:
        raise RuntimeError(
            f"expected {expected_count} non-empty prompts, found {len(prompts)}: {path}"
        )
    return prompts


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    protocol = manifest.get("protocol", {})
    prompt_count = int(protocol.get("expected_prompt_count", 0))
    stride = int(protocol.get("vae_temporal_stride", 0))
    if prompt_count <= 0:
        errors.append("protocol.expected_prompt_count must be positive")
    try:
        backbones = index_by_id(manifest.get("backbones", []), "backbone")
        methods = index_by_id(manifest.get("methods", []), "method")
        durations = index_by_id(protocol.get("durations", []), "duration")
        matrices = index_by_id(manifest.get("matrices", []), "matrix")
    except (TypeError, ValueError) as exc:
        return [str(exc)]

    for duration_id, duration in durations.items():
        latent_frames = int(duration.get("num_output_frames", 0))
        actual = int(duration.get("expected_pixel_frames", 0))
        try:
            expected = expected_pixel_frames(latent_frames, stride)
        except ValueError as exc:
            errors.append(f"duration {duration_id}: {exc}")
            continue
        if actual != expected:
            errors.append(
                f"duration {duration_id}: expected_pixel_frames={actual}, formula={expected}"
            )

    for matrix_id, matrix in matrices.items():
        unknown_backbones = sorted(set(matrix.get("backbones", [])) - set(backbones))
        unknown_methods = sorted(set(matrix.get("methods", [])) - set(methods))
        unknown_durations = sorted(set(matrix.get("durations", [])) - set(durations))
        if unknown_backbones:
            errors.append(f"matrix {matrix_id}: unknown backbones {unknown_backbones}")
        if unknown_methods:
            errors.append(f"matrix {matrix_id}: unknown methods {unknown_methods}")
        if unknown_durations:
            errors.append(f"matrix {matrix_id}: unknown durations {unknown_durations}")
        computed_jobs = (
            len(matrix.get("backbones", []))
            * len(matrix.get("methods", []))
            * len(matrix.get("durations", []))
        )
        if int(matrix.get("expected_jobs", -1)) != computed_jobs:
            errors.append(
                f"matrix {matrix_id}: expected_jobs={matrix.get('expected_jobs')}, "
                f"computed={computed_jobs}"
            )
        computed_videos = computed_jobs * prompt_count
        if int(matrix.get("expected_videos", -1)) != computed_videos:
            errors.append(
                f"matrix {matrix_id}: expected_videos={matrix.get('expected_videos')}, "
                f"computed={computed_videos}"
            )
    return errors


def template_for(
    backbone: dict[str, Any], method: dict[str, Any], duration_id: str
) -> str:
    adapter = str(method["adapter"])
    if adapter == "native":
        return str(backbone.get("native_template", ""))
    if adapter in {"latentmem", "density_kv"}:
        return str(backbone.get("latentmem_template", ""))
    method_templates = method.get("templates", {})
    if isinstance(method_templates, dict):
        selected = method_templates.get(backbone["id"], "")
        if isinstance(selected, dict):
            selected = selected.get(duration_id, "")
        return str(selected)
    return ""


def _matches_filter(value: str, selected: set[str] | None) -> bool:
    return selected is None or value in selected


def expand_jobs(
    manifest: dict[str, Any],
    *,
    repo_root: Path,
    output_root: Path,
    matrix_filter: set[str] | None = None,
    backbone_filter: set[str] | None = None,
    method_filter: set[str] | None = None,
    duration_filter: set[str] | None = None,
) -> list[Job]:
    protocol = manifest["protocol"]
    prompt_count = int(protocol["expected_prompt_count"])
    backbones = index_by_id(manifest["backbones"], "backbone")
    methods = index_by_id(manifest["methods"], "method")
    durations = index_by_id(protocol["durations"], "duration")
    jobs: list[Job] = []
    seen: set[str] = set()
    for matrix in manifest["matrices"]:
        matrix_id = str(matrix["id"])
        matrix_has_comparison = len(matrix["methods"]) > 1
        if not _matches_filter(matrix_id, matrix_filter):
            continue
        for backbone_id in matrix["backbones"]:
            if not _matches_filter(backbone_id, backbone_filter):
                continue
            backbone = backbones[backbone_id]
            for method_id in matrix["methods"]:
                if not _matches_filter(method_id, method_filter):
                    continue
                method = methods[method_id]
                for duration_id in matrix["durations"]:
                    if not _matches_filter(duration_id, duration_filter):
                        continue
                    duration = durations[duration_id]
                    template = template_for(backbone, method, duration_id)
                    job_id = "__".join(
                        [matrix_id, duration_id, backbone_id, method_id]
                    )
                    if job_id in seen:
                        raise RuntimeError(f"duplicate expanded job: {job_id}")
                    seen.add(job_id)
                    blockers: list[str] = []
                    if backbone.get("status") != "ready":
                        blockers.append(
                            f"backbone:{backbone.get('status', 'unknown')}"
                        )
                    if method.get("status") != "ready":
                        blockers.append(f"method:{method.get('status', 'unknown')}")
                    if not template:
                        blockers.append("template:not_declared")
                    elif not (repo_root / template).is_file():
                        blockers.append(f"template:missing:{template}")
                    job_root = output_root / "sources" / matrix_id / duration_id
                    output_dir = job_root / backbone_id / method_id
                    jobs.append(
                        Job(
                            job_id=job_id,
                            matrix_id=matrix_id,
                            backbone_id=backbone_id,
                            method_id=method_id,
                            duration_id=duration_id,
                            rank_group=(
                                f"{matrix_id}::{duration_id}::{backbone_id}"
                                if matrix_has_comparison
                                else None
                            ),
                            num_output_frames=int(duration["num_output_frames"]),
                            expected_pixel_frames=int(duration["expected_pixel_frames"]),
                            expected_videos=prompt_count,
                            template=template,
                            adapter=str(method["adapter"]),
                            readiness="ready" if not blockers else "blocked",
                            blockers=tuple(blockers),
                            output_dir=str(output_dir),
                            config_path=str(
                                output_root / "config_snapshots" / f"{job_id}.yaml"
                            ),
                            log_path=str(output_root / "logs" / f"{job_id}.log"),
                        )
                    )
    return jobs


def collect_declared_assets(
    manifest: dict[str, Any], selected_jobs: Sequence[Job]
) -> list[str]:
    backbones = index_by_id(manifest["backbones"], "backbone")
    methods = index_by_id(manifest["methods"], "method")
    assets = set(str(path) for path in manifest["protocol"].get("common_assets", []))
    for job in selected_jobs:
        for path in backbones[job.backbone_id].get("assets", []):
            assets.add(str(path))
        checkpoint = backbones[job.backbone_id].get("checkpoint")
        if checkpoint:
            assets.add(str(checkpoint))
        for path in methods[job.method_id].get("assets", []):
            assets.add(str(path))
    return sorted(assets)


def audit_assets(repo_root: Path, assets: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for relative in assets:
        path = repo_root / relative
        rows.append(
            {
                "path": relative,
                "exists": path.is_file(),
                "bytes": path.stat().st_size if path.is_file() else None,
            }
        )
    return rows


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise RuntimeError(
            "OmegaConf is required only for prepare/run; activate the LongLive-RAG environment"
        ) from exc
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(payload, dict):
        raise TypeError(f"expected YAML mapping: {path}")
    return payload


def _save_yaml(path: Path, payload: dict[str, Any]) -> None:
    from omegaconf import OmegaConf

    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(payload), path)


def _strip_retrieval_config(model_kwargs: dict[str, Any]) -> None:
    model_kwargs["memory_size"] = 0
    model_kwargs["recent_exclude"] = 0
    model_kwargs["use_latentmem"] = True
    model_kwargs["compression_method"] = "avg_pool"
    for key in ("ae_ckpt", "memory_selection"):
        model_kwargs.pop(key, None)


def validate_materialized_job_config(
    manifest: Mapping[str, Any], job: Job, config: Mapping[str, Any], *, repo_root: Path
) -> None:
    expected_common = {
        "data_path": str(repo_root / manifest["protocol"]["prompt_file"]),
        "output_folder": job.output_dir,
        "inference_iter": -1,
        "skip_existing": True,
        "num_output_frames": job.num_output_frames,
        "seed": int(manifest["protocol"]["seed"]),
        "num_samples": 1,
        "save_with_index": True,
    }
    mismatch = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in expected_common.items()
        if config.get(key) != value
    }
    if mismatch:
        raise RuntimeError(f"{job.job_id}: common generation contract mismatch: {mismatch}")

    if job.backbone_id != "causal_forcing_pp_2step":
        return
    backbone = index_by_id(manifest["backbones"], "backbone")[job.backbone_id]
    expected_cfpp = {
        "generator_ckpt": backbone["checkpoint"],
        "denoising_step_list": [1000, 500],
        "denoising_step_list_first_chunk": [1000, 750, 500, 250],
        "warp_denoising_step": True,
        "num_frame_per_block": 1,
        "use_ema": True,
        "strict_checkpoint_load": True,
    }
    cfpp_mismatch = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in expected_cfpp.items()
        if config.get(key) != value
    }
    if cfpp_mismatch:
        raise RuntimeError(
            f"{job.job_id}: Causal-Forcing++ protocol mismatch: {cfpp_mismatch}"
        )


def materialize_job_config(
    manifest: dict[str, Any],
    job: Job,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    if job.readiness != "ready":
        raise RuntimeError(f"cannot materialize blocked job {job.job_id}: {job.blockers}")
    methods = index_by_id(manifest["methods"], "method")
    backbones = index_by_id(manifest["backbones"], "backbone")
    method = methods[job.method_id]
    backbone = backbones[job.backbone_id]
    config = copy.deepcopy(_load_yaml(repo_root / job.template))
    config["data_path"] = str(repo_root / manifest["protocol"]["prompt_file"])
    config["output_folder"] = job.output_dir
    config["inference_iter"] = -1
    config["skip_existing"] = True
    config["num_output_frames"] = job.num_output_frames
    config["seed"] = int(manifest["protocol"]["seed"])
    config["num_samples"] = 1
    config["save_with_index"] = True
    config["reset_seed_per_prompt"] = True
    config["strict_checkpoint_load"] = True
    config.pop("idx_offset", None)
    for key, value in backbone.get("long_run_overrides", {}).items():
        if key == "model_kwargs":
            config.setdefault("model_kwargs", {}).update(copy.deepcopy(value))
        else:
            config[key] = copy.deepcopy(value)

    if method["adapter"] == "density_kv":
        model_kwargs = config.setdefault("model_kwargs", {})
        _strip_retrieval_config(model_kwargs)
        model_kwargs["density_kv"] = copy.deepcopy(method["density_kv"])
    elif method["adapter"] == "latentmem":
        model_kwargs = config.setdefault("model_kwargs", {})
        expected = {
            "memory_size": 6,
            "recent_exclude": 5,
            "use_latentmem": True,
            "compression_method": "ae",
        }
        mismatch = {
            key: {"expected": value, "actual": model_kwargs.get(key)}
            for key, value in expected.items()
            if model_kwargs.get(key) != value
        }
        if mismatch:
            raise RuntimeError(f"{job.job_id}: LongLive-RAG template mismatch: {mismatch}")
        model_kwargs.pop("density_kv", None)
    elif method["adapter"] == "native":
        model_kwargs = config.setdefault("model_kwargs", {})
        if model_kwargs.get("memory_size", 0):
            raise RuntimeError(f"{job.job_id}: native template enables memory")
        model_kwargs.pop("density_kv", None)
    elif method["adapter"] == "infinity_rope":
        model_kwargs = config.setdefault("model_kwargs", {})
        infinity_rope = model_kwargs.get("infinity_rope")
        if not isinstance(infinity_rope, dict):
            raise RuntimeError(
                f"{job.job_id}: Infinity-RoPE template lacks model_kwargs.infinity_rope"
            )
        expected = {
            "enabled": True,
            "block_relativistic_rope": True,
            "kv_flush": False,
            "rope_cut": False,
            "static_single_prompt": True,
            "attention_budget_frames": 12,
            "sink_frames": 1,
            "upstream_revision": method["upstream_revision"],
        }
        mismatch = {
            key: {"expected": value, "actual": infinity_rope.get(key)}
            for key, value in expected.items()
            if infinity_rope.get(key) != value
        }
        if mismatch:
            raise RuntimeError(
                f"{job.job_id}: Infinity-RoPE template mismatch: {mismatch}"
            )
        if model_kwargs.get("local_attn_size") != 12:
            raise RuntimeError(
                f"{job.job_id}: Infinity-RoPE must use a 12-frame attention budget"
            )
        if model_kwargs.get("sink_size") != 1:
            raise RuntimeError(
                f"{job.job_id}: Infinity-RoPE must use one sink frame"
            )
        if model_kwargs.get("memory_size", 0):
            raise RuntimeError(
                f"{job.job_id}: Infinity-RoPE template unexpectedly enables retrieval memory"
            )
        model_kwargs.pop("density_kv", None)
    elif method["adapter"] == "deep_forcing":
        model_kwargs = config.setdefault("model_kwargs", {})
        deep_forcing = model_kwargs.get("deep_forcing")
        if not isinstance(deep_forcing, dict):
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing template lacks model_kwargs.deep_forcing"
            )
        expected = {
            "enabled": True,
            "capacity_frames": 12,
            "recent_frames": 4,
            "fusion": "sum",
            "keep_sinks": True,
            "topc_max_reuse": 7,
            "rope_semantics": "official_code_compat",
            "upstream_revision": method["upstream_revision"],
        }
        mismatch = {
            key: {"expected": value, "actual": deep_forcing.get(key)}
            for key, value in expected.items()
            if deep_forcing.get(key) != value
        }
        if mismatch:
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing template mismatch: {mismatch}"
            )
        if model_kwargs.get("local_attn_size") != 12:
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing must use a 12-frame physical cache"
            )
        if model_kwargs.get("sink_size") != 1:
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing must use one sink frame"
            )
        if model_kwargs.get("memory_size", 0) or model_kwargs.get(
            "use_latentmem", False
        ):
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing must use the native roped-K cache"
            )
        infinity_rope = model_kwargs.get("infinity_rope")
        if isinstance(infinity_rope, dict) and infinity_rope.get("enabled", False):
            raise RuntimeError(
                f"{job.job_id}: Deep Forcing and Infinity-RoPE are mutually exclusive"
            )
        model_kwargs.pop("density_kv", None)
    else:
        raise RuntimeError(
            f"adapter {method['adapter']} must provide a dedicated ready template before running"
        )
    validate_materialized_job_config(manifest, job, config, repo_root=repo_root)
    return config


def materialize_configs(
    manifest: dict[str, Any], jobs: Sequence[Job], *, repo_root: Path
) -> list[dict[str, Any]]:
    rows = []
    for job in jobs:
        config = materialize_job_config(manifest, job, repo_root=repo_root)
        config_path = Path(job.config_path)
        _save_yaml(config_path, config)
        rows.append({**asdict(job), "materialized": True})
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def inference_source_fingerprint(repo_root: Path) -> dict[str, Any]:
    files: set[Path] = set()
    for relative in INFERENCE_SOURCE_PATHS:
        path = repo_root / relative
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(candidate for candidate in path.rglob("*.py") if candidate.is_file())
        else:
            raise FileNotFoundError(f"inference source path is missing: {path}")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in sorted(files, key=lambda item: item.relative_to(repo_root).as_posix()):
        relative = path.relative_to(repo_root).as_posix()
        data = path.read_bytes()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
        total_bytes += len(data)
    return {
        "paths": list(INFERENCE_SOURCE_PATHS),
        "python_files": sum(path.suffix == ".py" for path in files),
        "bytes": total_bytes,
        "sha256": digest.hexdigest(),
    }


def runtime_environment_fingerprint(python: str) -> dict[str, Any]:
    script = (
        "import importlib.metadata as m, json, platform, sys\n"
        f"names = {list(RUNTIME_PACKAGE_NAMES)!r}\n"
        "versions = {}\n"
        "for n in names:\n"
        " try: versions[n]=m.version(n)\n"
        " except m.PackageNotFoundError: versions[n]=None\n"
        "print(json.dumps({'python':sys.executable,'python_version':platform.python_version(),"
        "'packages':versions},sort_keys=True))"
    )
    output = subprocess.check_output([python, "-c", script], text=True).strip()
    payload = json.loads(output)
    if not isinstance(payload, dict) or not payload.get("python"):
        raise RuntimeError(f"cannot fingerprint runtime environment: {python}")
    reported_python = Path(str(payload["python"])).absolute()
    # Preserve the environment entry point. Resolving a conda symlink to
    # /usr/bin/python makes contract rechecks run outside the measured env.
    payload["python"] = str(reported_python)
    payload["python_realpath"] = str(reported_python.resolve())
    return payload


def _runtime_asset_paths(
    payload: Any,
    *,
    repo_root: Path,
    key_path: tuple[str, ...] = (),
) -> set[Path]:
    paths: set[Path] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            paths.update(
                _runtime_asset_paths(
                    value,
                    repo_root=repo_root,
                    key_path=(*key_path, str(key)),
                )
            )
        return paths
    if isinstance(payload, list):
        for value in payload:
            paths.update(
                _runtime_asset_paths(value, repo_root=repo_root, key_path=key_path)
            )
        return paths
    if not isinstance(payload, str) or not key_path:
        return paths
    key = key_path[-1].lower()
    if key == "model_name":
        paths.add(repo_root / "wan_models" / payload)
    elif key == "data_path" or "ckpt" in key or "checkpoint" in key:
        path = Path(payload)
        paths.add(path if path.is_absolute() else repo_root / path)
    return paths


def runtime_asset_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_file():
        stat = resolved.stat()
        cache_key = (
            str(resolved),
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        cached = _FILE_IDENTITY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        identity = {
            "path": str(resolved),
            "kind": "file",
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "sha256": sha256(resolved),
        }
        _FILE_IDENTITY_CACHE[cache_key] = identity
        return identity
    if resolved.is_dir():
        candidates = sorted(
            (item for item in resolved.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(resolved).as_posix(),
        )
        metadata_digest = hashlib.sha256()
        entries: list[tuple[Path, str, os.stat_result]] = []
        total_bytes = 0
        for candidate in candidates:
            stat = candidate.stat()
            relative = candidate.relative_to(resolved).as_posix()
            metadata_digest.update(
                (
                    f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\0"
                    f"{stat.st_ctime_ns}\0"
                ).encode("utf-8")
            )
            entries.append((candidate, relative, stat))
            total_bytes += stat.st_size
        metadata_sha256 = metadata_digest.hexdigest()
        cache_key = (str(resolved), metadata_sha256)
        cached = _DIRECTORY_IDENTITY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        content_digest = hashlib.sha256()
        for candidate, relative, _ in entries:
            file_identity = runtime_asset_identity(candidate)
            content_digest.update(relative.encode("utf-8"))
            content_digest.update(b"\0")
            content_digest.update(str(file_identity["sha256"]).encode("ascii"))
            content_digest.update(b"\0")
        identity = {
            "path": str(resolved),
            "kind": "directory",
            "files": len(entries),
            "bytes": total_bytes,
            "metadata_sha256": metadata_sha256,
            "content_sha256": content_digest.hexdigest(),
        }
        _DIRECTORY_IDENTITY_CACHE[cache_key] = identity
        return identity
    raise FileNotFoundError(f"runtime asset is missing: {resolved}")


def build_job_contracts(
    jobs: Sequence[Job],
    *,
    repo_root: Path,
    manifest_path: Path,
    python: str = sys.executable,
) -> dict[str, dict[str, Any]]:
    source = inference_source_fingerprint(repo_root)
    runtime_environment = runtime_environment_fingerprint(python)
    manifest_identity = {
        "path": str(manifest_path.resolve()),
        "sha256": sha256(manifest_path),
    }
    asset_cache: dict[Path, dict[str, Any]] = {}
    contracts: dict[str, dict[str, Any]] = {}
    for job in jobs:
        config_path = Path(job.config_path)
        config = _load_yaml(config_path)
        asset_paths = sorted(
            _runtime_asset_paths(config, repo_root=repo_root), key=lambda item: str(item.resolve())
        )
        assets = []
        for asset_path in asset_paths:
            resolved = asset_path.resolve()
            if resolved not in asset_cache:
                asset_cache[resolved] = runtime_asset_identity(resolved)
            assets.append(asset_cache[resolved])
        contracts[job.job_id] = {
            "schema_version": RUN_CONTRACT_SCHEMA_VERSION,
            "job_id": job.job_id,
            "matrix_id": job.matrix_id,
            "backbone_id": job.backbone_id,
            "method_id": job.method_id,
            "duration_id": job.duration_id,
            "manifest": manifest_identity,
            "config": {
                "path": str(config_path.resolve()),
                "sha256": sha256(config_path),
            },
            "inference_source": source,
            "runtime_environment": runtime_environment,
            "runtime_assets": assets,
        }
    return contracts


def run_contract_path(job: Job) -> Path:
    return Path(job.output_dir) / RUN_CONTRACT_NAME


def run_contract_status(job: Job, contract: Mapping[str, Any]) -> dict[str, str]:
    return {
        "run_contract_path": str(run_contract_path(job)),
        "run_contract_sha256": json_sha256(contract),
    }


def verify_run_contract(
    job: Job, expected: Mapping[str, Any]
) -> tuple[bool, str | None]:
    path = run_contract_path(job)
    if not path.is_file():
        return False, f"run contract is missing: {path}"
    try:
        actual = read_json(path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return False, f"run contract is unreadable: {type(exc).__name__}: {exc}"
    if actual != expected:
        return (
            False,
            "run contract mismatch: "
            f"expected {json_sha256(expected)}, found {json_sha256(actual)}",
        )
    return True, None


def rebuild_job_contract(
    job: Job,
    planned: Mapping[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    manifest = planned.get("manifest")
    if not isinstance(manifest, Mapping) or not manifest.get("path"):
        raise RuntimeError(f"{job.job_id}: planned contract has no manifest path")
    runtime_environment = planned.get("runtime_environment")
    if not isinstance(runtime_environment, Mapping) or not runtime_environment.get("python"):
        raise RuntimeError(f"{job.job_id}: planned contract has no Python identity")
    return build_job_contracts(
        [job],
        repo_root=repo_root,
        manifest_path=Path(str(manifest["path"])),
        python=str(runtime_environment["python"]),
    )[job.job_id]


def probe_frame_count(path: Path) -> int:
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ],
        text=True,
    ).strip()
    return int(output)


def completed_videos(job: Job) -> list[Path]:
    return sorted(Path(job.output_dir).glob("*.mp4"))


def video_prompt_index(path: Path) -> int | None:
    match = VIDEO_FILENAME_RE.fullmatch(path.name)
    return None if match is None else int(match.group(1))


def verify_job_outputs(
    job: Job, *, verify_media: bool, hash_videos: bool
) -> tuple[bool, list[dict[str, Any]], str | None]:
    videos = completed_videos(job)
    if len(videos) != job.expected_videos:
        return False, [], f"expected {job.expected_videos} videos, found {len(videos)}"
    rows = []
    prompt_ids: list[int] = []
    for video in videos:
        prompt_id = video_prompt_index(video)
        if prompt_id is None:
            return False, rows, f"invalid generated video filename: {video.name}"
        prompt_ids.append(prompt_id)
        row: dict[str, Any] = {
            "path": str(video),
            "bytes": video.stat().st_size,
        }
        if verify_media:
            frame_count = probe_frame_count(video)
            row["frame_count"] = frame_count
            if frame_count != job.expected_pixel_frames:
                return (
                    False,
                    rows + [row],
                    f"{video}: expected {job.expected_pixel_frames} frames, found {frame_count}",
                )
        if hash_videos:
            row["sha256"] = sha256(video)
        rows.append(row)
    expected_prompt_ids = list(range(job.expected_videos))
    if sorted(prompt_ids) != expected_prompt_ids:
        return (
            False,
            rows,
            "generated videos must cover prompt IDs 0.."
            f"{job.expected_videos - 1} exactly once",
        )
    return True, rows, None


def verify_partial_job_outputs(job: Job, *, verify_media: bool) -> str | None:
    videos = completed_videos(job)
    if len(videos) > job.expected_videos:
        return f"expected at most {job.expected_videos} videos, found {len(videos)}"
    prompt_ids: list[int] = []
    for video in videos:
        prompt_id = video_prompt_index(video)
        if prompt_id is None:
            return f"invalid generated video filename: {video.name}"
        if prompt_id < 0 or prompt_id >= job.expected_videos:
            return f"generated video prompt ID is out of range: {video.name}"
        prompt_ids.append(prompt_id)
    if len(set(prompt_ids)) != len(prompt_ids):
        return "partial generated videos contain duplicate prompt IDs"
    if not verify_media:
        return None
    for video in videos:
        try:
            frame_count = probe_frame_count(video)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return f"{video}: media probe failed: {type(exc).__name__}: {exc}"
        if frame_count != job.expected_pixel_frames:
            return (
                f"{video}: expected {job.expected_pixel_frames} frames, "
                f"found {frame_count}"
            )
    return None


def run_one_job(
    job: Job,
    *,
    run_contract: Mapping[str, Any],
    suite_lock_fd: int,
    gpu: int,
    python: str,
    repo_root: Path,
    verify_media: bool,
    hash_videos: bool,
) -> dict[str, Any]:
    log_path = Path(job.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    contract_status = run_contract_status(job, run_contract)
    current_contract = rebuild_job_contract(job, run_contract, repo_root=repo_root)
    if current_contract != run_contract:
        return {
            **asdict(job),
            **contract_status,
            "gpu": gpu,
            "returncode": 97,
            "elapsed_seconds": 0.0,
            "state": "failed",
            "error": (
                "pre-run contract changed: planned "
                f"{json_sha256(run_contract)}, found {json_sha256(current_contract)}"
            ),
        }
    write_json(run_contract_path(job), run_contract)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [python, "inference.py", "--config_path", job.config_path],
            cwd=repo_root,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            pass_fds=(suite_lock_fd,),
        )
    result: dict[str, Any] = {
        **asdict(job),
        **contract_status,
        "gpu": gpu,
        "returncode": int(process.returncode),
        "elapsed_seconds": time.time() - started,
        "state": "failed" if process.returncode else "verifying",
    }
    final_contract = rebuild_job_contract(job, run_contract, repo_root=repo_root)
    if final_contract != run_contract:
        result.update(
            returncode=97,
            state="failed",
            error=(
                "post-run contract changed: planned "
                f"{json_sha256(run_contract)}, found {json_sha256(final_contract)}"
            ),
        )
        return result
    if process.returncode == 0:
        ok, videos, error = verify_job_outputs(
            job, verify_media=verify_media, hash_videos=hash_videos
        )
        result["videos"] = videos
        result["state"] = "complete" if ok else "failed"
        if not ok:
            result["returncode"] = 99
            result["error"] = error
    return result


def run_jobs(
    jobs: Sequence[Job],
    *,
    run_contracts: Mapping[str, Mapping[str, Any]],
    gpus: Sequence[int],
    python: str,
    repo_root: Path,
    output_root: Path,
    resume: bool,
    verify_media: bool,
    hash_videos: bool,
) -> dict[str, Any]:
    if not gpus:
        raise ValueError("at least one GPU is required")
    suite_lock_handle = acquire_suite_lock(output_root)
    status_path = output_root / "suite_status.json"
    queued: queue.Queue[Job] = queue.Queue()
    completed: dict[str, dict[str, Any]] = {}
    status: dict[str, Any] = {
        "phase": "running",
        "started_at_unix": time.time(),
        "resume": resume,
        "jobs": [],
    }
    for job in jobs:
        run_contract = run_contracts[job.job_id]
        contract_status = run_contract_status(job, run_contract)
        existing_videos = completed_videos(job)
        if not resume and existing_videos:
            row = {
                **asdict(job),
                **contract_status,
                "state": "failed",
                "gpu": None,
                "returncode": 98,
                "elapsed_seconds": 0.0,
                "unsafe_resume": True,
                "error": (
                    "existing videos require --resume and a matching run contract; "
                    f"found {len(existing_videos)}"
                ),
            }
            completed[job.job_id] = row
            status["jobs"].append(row)
            continue
        if resume:
            if existing_videos:
                contract_ok, contract_error = verify_run_contract(job, run_contract)
                partial_error = (
                    verify_partial_job_outputs(job, verify_media=verify_media)
                    if contract_ok
                    else None
                )
                if not contract_ok or partial_error is not None:
                    error = contract_error or partial_error
                    row = {
                        **asdict(job),
                        **contract_status,
                        "state": "failed",
                        "gpu": None,
                        "returncode": 98,
                        "elapsed_seconds": 0.0,
                        "unsafe_resume": True,
                        "error": f"unsafe resume refused: {error}",
                    }
                    completed[job.job_id] = row
                    status["jobs"].append(row)
                    continue
            ok, videos, error = verify_job_outputs(
                job, verify_media=verify_media, hash_videos=hash_videos
            )
            if ok:
                row = {
                    **asdict(job),
                    **contract_status,
                    "state": "complete",
                    "resumed_existing": True,
                    "gpu": None,
                    "returncode": 0,
                    "elapsed_seconds": 0.0,
                    "videos": videos,
                }
                completed[job.job_id] = row
                status["jobs"].append(row)
                continue
            if completed_videos(job):
                status["jobs"].append(
                    {
                        **asdict(job),
                        **contract_status,
                        "state": "queued",
                        "resume_recheck": error,
                    }
                )
            else:
                status["jobs"].append(
                    {**asdict(job), **contract_status, "state": "queued"}
                )
        else:
            status["jobs"].append(
                {**asdict(job), **contract_status, "state": "queued"}
            )
        queued.put(job)
    write_json(status_path, status)
    lock = threading.Lock()

    def worker(gpu: int) -> None:
        while True:
            try:
                job = queued.get_nowait()
            except queue.Empty:
                return
            started = time.time()
            try:
                with lock:
                    for row in status["jobs"]:
                        if row["job_id"] == job.job_id:
                            row.update({"state": "running", "gpu": gpu})
                    write_json(status_path, status)
                result = run_one_job(
                    job,
                    run_contract=run_contracts[job.job_id],
                    suite_lock_fd=suite_lock_handle.fileno(),
                    gpu=gpu,
                    python=python,
                    repo_root=repo_root,
                    verify_media=verify_media,
                    hash_videos=hash_videos,
                )
            except Exception as exc:
                result = {
                    **asdict(job),
                    **run_contract_status(job, run_contracts[job.job_id]),
                    "gpu": gpu,
                    "returncode": 96,
                    "elapsed_seconds": time.time() - started,
                    "state": "failed",
                    "error": f"worker exception: {type(exc).__name__}: {exc}",
                }
            finally:
                with lock:
                    completed[job.job_id] = result
                    for index, row in enumerate(status["jobs"]):
                        if row["job_id"] == job.job_id:
                            status["jobs"][index] = result
                    write_json(status_path, status)
                queued.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [row for row in completed.values() if row.get("returncode") != 0]
    missing_jobs = sorted({job.job_id for job in jobs} - set(completed))
    status["phase"] = "failed" if failures or missing_jobs else "complete"
    status["completed_at_unix"] = time.time()
    status["failures"] = failures
    status["missing_completed_jobs"] = missing_jobs
    write_json(status_path, status)
    suite_lock_handle.close()
    return status


def parse_csv_filter(values: Sequence[str]) -> set[str] | None:
    selected = {
        item.strip()
        for value in values
        for item in value.split(",")
        if item.strip()
    }
    return selected or None


def build_audit(
    manifest: dict[str, Any],
    jobs: Sequence[Job],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    assets = audit_assets(repo_root, collect_declared_assets(manifest, jobs))
    ready = [job for job in jobs if job.readiness == "ready"]
    blocked = [job for job in jobs if job.readiness != "ready"]
    return {
        "suite_id": manifest["suite_id"],
        "manifest_errors": validate_manifest(manifest),
        "selected_jobs": len(jobs),
        "selected_videos": sum(job.expected_videos for job in jobs),
        "ready_jobs": len(ready),
        "blocked_jobs": len(blocked),
        "missing_assets": [row for row in assets if not row["exists"]],
        "assets": assets,
        "jobs": [asdict(job) for job in jobs],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--action", choices=("audit", "prepare", "run"), default="audit")
    parser.add_argument("--matrix", action="append", default=[])
    parser.add_argument("--backbone", action="append", default=[])
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--duration", action="append", default=[])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--densitykv-backend", choices=(
        "reference", "cached", "fused", "archived_cached", "measured_b3",
    ))
    parser.add_argument("--skip-unready", action="store_true")
    parser.add_argument("--require-assets", action="store_true")
    parser.add_argument("--gpus", default="")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-verify-media", action="store_true")
    parser.add_argument(
        "--hash-videos", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest = read_json(manifest_path)
    if args.densitykv_backend:
        for method in manifest["methods"]:
            if method["adapter"] == "density_kv":
                method["density_kv"]["prefix_backend"] = args.densitykv_backend
    manifest_errors = validate_manifest(manifest)
    if manifest_errors:
        print(json.dumps({"manifest_errors": manifest_errors}, indent=2))
        return 2
    output_root = args.output_root or Path(manifest["output_root"])
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    jobs = expand_jobs(
        manifest,
        repo_root=repo_root,
        output_root=output_root,
        matrix_filter=parse_csv_filter(args.matrix),
        backbone_filter=parse_csv_filter(args.backbone),
        method_filter=parse_csv_filter(args.method),
        duration_filter=parse_csv_filter(args.duration),
    )
    if not jobs:
        raise SystemExit("selection produced no jobs")
    audit = build_audit(manifest, jobs, repo_root=repo_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "suite_audit.json", audit)
    write_json(output_root / "suite_manifest_snapshot.json", manifest)
    if args.action == "audit":
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0

    blocked = [job for job in jobs if job.readiness != "ready"]
    if blocked and not args.skip_unready:
        print(
            json.dumps(
                {
                    "error": "selected suite contains blocked jobs",
                    "blocked": [asdict(job) for job in blocked],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 3
    runnable = [job for job in jobs if job.readiness == "ready"]
    if not runnable:
        raise SystemExit("selection contains no runnable jobs")
    if args.require_assets or args.action == "run":
        missing = audit["missing_assets"]
        if missing:
            print(json.dumps({"error": "missing assets", "missing": missing}, indent=2))
            return 4
        validate_prompt_file(
            repo_root / manifest["protocol"]["prompt_file"],
            int(manifest["protocol"]["expected_prompt_count"]),
        )
    materialized = materialize_configs(manifest, runnable, repo_root=repo_root)
    write_json(output_root / "run_plan.json", materialized)
    if args.action == "prepare":
        print(json.dumps({"prepared_jobs": len(materialized), "output_root": str(output_root)}, indent=2))
        return 0
    run_contracts = build_job_contracts(
        runnable,
        repo_root=repo_root,
        manifest_path=manifest_path,
        python=args.python,
    )
    write_json(
        output_root / "run_contract_plan.json",
        {
            "schema_version": RUN_CONTRACT_SCHEMA_VERSION,
            "jobs": [
                {
                    "job_id": job.job_id,
                    **run_contract_status(job, run_contracts[job.job_id]),
                }
                for job in runnable
            ],
        },
    )
    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    status = run_jobs(
        runnable,
        run_contracts=run_contracts,
        gpus=gpus,
        python=args.python,
        repo_root=repo_root,
        output_root=output_root,
        resume=args.resume,
        verify_media=not args.no_verify_media,
        hash_videos=args.hash_videos,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status["phase"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
