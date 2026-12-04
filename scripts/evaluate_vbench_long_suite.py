#!/usr/bin/env python3
"""Run and aggregate the official VBench-Long evaluator for experiment suites.

The wrapper deliberately does not reimplement any VBench metric.  It validates
an official VBench checkout, stages one flat input directory per experiment
run, invokes ``vbench2_beta_long/eval_long.py``, preserves every upstream JSON,
and rejects incomplete or malformed evaluator output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


SCHEMA_VERSION = 2
REVIEWED_VBENCH_REVISION = "45e79ec14e69a2187202c675d2dbce1a71843d53"
OFFICIAL_VBENCH_REMOTE = "github.com/Vchitect/VBench"
VBENCH_LONG_METRICS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
)
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov"}
REQUIRED_VBENCH_FILES = (
    "vbench/__init__.py",
    "vbench/utils.py",
    "vbench2_beta_long/__init__.py",
    "vbench2_beta_long/eval_long.py",
    "vbench2_beta_long/VBench_full_info.json",
    "vbench2_beta_long/configs/clip_length_mix.yaml",
    "vbench2_beta_long/configs/slow_fast_params.yaml",
    "vbench2_beta_long/configs/subject_mapping_table.yaml",
    "vbench2_beta_long/configs/background_mapping_table.yaml",
    *(f"vbench2_beta_long/{metric}.py" for metric in VBENCH_LONG_METRICS),
)
STANDARD_METADATA_COLUMNS = (
    "backbone",
    "method",
    "duration_seconds",
    "seed",
    "rank_group",
)
RANK_TIE_ABS_TOLERANCE = 1e-12
AGGREGATE_ABS_TOLERANCE = 1e-12
METRIC_AGGREGATION_RULES: Mapping[str, Mapping[str, Any]] = {
    "subject_consistency": {
        "per_video_list_index": 1,
        "rule": "arithmetic_mean",
    },
    "background_consistency": {
        "per_video_list_index": 1,
        "rule": "arithmetic_mean",
    },
    "motion_smoothness": {
        "per_video_list_index": 2,
        "rule": "arithmetic_mean",
    },
    "dynamic_degree": {
        "per_video_list_index": 2,
        "rule": "arithmetic_mean",
    },
    "aesthetic_quality": {
        "per_video_list_index": 2,
        "rule": "arithmetic_mean",
    },
    "imaging_quality": {
        "per_video_list_index": 2,
        "rule": "arithmetic_mean_divided_by_100",
    },
}
RUNTIME_PACKAGE_MODULES: Mapping[str, tuple[str, ...]] = {
    "torch": ("torch",),
    "torchvision": ("torchvision",),
    "av": ("av",),
    "opencv": ("cv2", "opencv-python", "opencv-python-headless"),
    "decord": ("decord",),
    "scenedetect": ("scenedetect",),
    "numpy": ("numpy",),
    "scipy": ("scipy",),
    "pillow": ("PIL", "Pillow"),
    "moviepy": ("moviepy",),
    "pyiqa": ("pyiqa",),
    "dreamsim": ("dreamsim",),
    "clip": ("clip", "openai-clip", "clip-anytorch"),
    "omegaconf": ("omegaconf",),
}
OFFLINE_ADAPTER_PATH = Path(__file__).with_name("run_vbench_long_offline.py")
FAST_MOTION_PATH = Path(__file__).with_name("vbench_fast_motion.py")
FAST_PERCEPTUAL_PATHS = (
    Path(__file__).with_name("vbench_fast_perceptual.py"),
    Path(__file__).with_name("vbench_fast_perceptual_adapter.py"),
)
DINOV2_REMOTE = "github.com/facebookresearch/dinov2"


class EvaluationError(RuntimeError):
    """Base class for an explicit, user-actionable suite failure."""


class ManifestError(EvaluationError):
    """The experiment manifest or its video inventory is invalid."""


class AssetError(EvaluationError):
    """The official evaluator, dependencies, or declared assets are missing."""


class ResultError(EvaluationError):
    """The official evaluator output is absent, malformed, or incomplete."""


@dataclass(frozen=True)
class VideoSpec:
    path: Path
    prompt: str | None = None
    video_id: str | None = None


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    videos: tuple[VideoSpec, ...]
    expected_video_count: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteSpec:
    source: Path
    runs: tuple[RunSpec, ...]
    output_root: Path | None
    vbench: Mapping[str, Any]


@dataclass(frozen=True)
class VBenchProvenance:
    root: Path
    revision: str
    remote: str
    dirty: bool
    source_sha256: Mapping[str, str]
    required_assets: tuple[Mapping[str, Any], ...]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def safe_run_id(value: Any) -> str:
    run_id = str(value).strip()
    if not run_id:
        raise ManifestError("run id must not be empty")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ManifestError(
            f"unsafe run id {run_id!r}; use letters, digits, '.', '_' or '-'"
        )
    return run_id


def resolve_path(value: str | os.PathLike[str], base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return expanded.resolve() if expanded.is_absolute() else (base / expanded).resolve()


def load_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestError(f"manifest does not exist: {path}")
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"invalid JSON manifest {path}: {exc}") from exc
    elif path.suffix.lower() in {".yaml", ".yml"}:
        try:
            from omegaconf import OmegaConf  # type: ignore
        except ImportError as exc:
            raise ManifestError(
                "YAML manifest requires the repository's omegaconf dependency; "
                "JSON manifests use only the standard library"
            ) from exc
        try:
            payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        except Exception as exc:
            raise ManifestError(f"invalid YAML manifest {path}: {exc}") from exc
    else:
        raise ManifestError(f"manifest must be .json, .yaml, or .yml: {path}")
    if not isinstance(payload, dict):
        raise ManifestError(f"manifest root must be an object: {path}")
    return payload


def locate_manifest(source: Path) -> tuple[Path | None, dict[str, Any]]:
    source = source.resolve()
    if source.is_file():
        return source, load_mapping(source)
    if not source.is_dir():
        raise ManifestError(f"suite source does not exist: {source}")
    for name in (
        "evaluation_manifest.json",
        "suite_status.json",
        "matrix_manifest.json",
        "suite_resolved.json",
    ):
        candidate = source / name
        if candidate.is_file():
            return candidate, load_mapping(candidate)
    return None, {
        "runs": [
            {
                "id": source.name,
                "videos_dir": str(source),
                "video_glob": "*",
            }
        ]
    }


def _load_prompt_map(value: Any, base: Path) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(key): str(prompt) for key, prompt in value.items()}
    path = resolve_path(str(value), base)
    payload = load_mapping(path)
    return {str(key): str(prompt) for key, prompt in payload.items()}


def _video_spec(value: Any, base: Path, prompt_map: Mapping[str, str]) -> VideoSpec:
    if isinstance(value, (str, os.PathLike)):
        path_value = str(value)
        prompt = prompt_map.get(path_value) or prompt_map.get(Path(path_value).name)
        return VideoSpec(path=resolve_path(path_value, base), prompt=prompt)
    if not isinstance(value, Mapping) or "path" not in value:
        raise ManifestError(f"video entry must be a path or an object with 'path': {value!r}")
    path_value = str(value["path"])
    prompt = value.get("prompt")
    if prompt is None:
        prompt = prompt_map.get(path_value) or prompt_map.get(Path(path_value).name)
    return VideoSpec(
        path=resolve_path(path_value, base),
        prompt=None if prompt is None else str(prompt),
        video_id=None if value.get("id") is None else str(value["id"]),
    )


def discover_videos(directory: Path, pattern: str, recursive: bool) -> list[Path]:
    if not directory.is_dir():
        raise ManifestError(f"videos_dir is not a directory: {directory}")
    iterator = directory.rglob(pattern) if recursive else directory.glob(pattern)
    return sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )


def _canonical_runs(payload: Mapping[str, Any], base: Path) -> list[RunSpec]:
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ManifestError("canonical manifest requires a non-empty 'runs' list")
    runs: list[RunSpec] = []
    for raw in raw_runs:
        if not isinstance(raw, Mapping):
            raise ManifestError(f"run entry must be an object: {raw!r}")
        run_id = safe_run_id(raw.get("id"))
        prompt_map = _load_prompt_map(raw.get("prompts") or raw.get("prompt_file"), base)
        if raw.get("videos") is not None:
            if not isinstance(raw["videos"], list):
                raise ManifestError(f"{run_id}: 'videos' must be a list")
            videos = [_video_spec(item, base, prompt_map) for item in raw["videos"]]
        elif raw.get("videos_dir") is not None:
            videos_dir = resolve_path(str(raw["videos_dir"]), base)
            paths = discover_videos(
                videos_dir,
                str(raw.get("video_glob", "*")),
                bool(raw.get("recursive", False)),
            )
            videos = [
                VideoSpec(
                    path=path,
                    prompt=prompt_map.get(str(path)) or prompt_map.get(path.name),
                )
                for path in paths
            ]
        else:
            raise ManifestError(f"{run_id}: set either 'videos' or 'videos_dir'")
        expected = int(raw.get("expected_video_count", len(videos)))
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ManifestError(f"{run_id}: metadata must be an object")
        runs.append(
            RunSpec(
                run_id=run_id,
                videos=tuple(videos),
                expected_video_count=expected,
                metadata=dict(metadata),
            )
        )
    return runs


def _status_runs(payload: Mapping[str, Any], base: Path) -> list[RunSpec]:
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ManifestError("suite status requires a non-empty 'jobs' list")
    runs: list[RunSpec] = []
    for job in jobs:
        if not isinstance(job, Mapping):
            raise ManifestError(f"job entry must be an object: {job!r}")
        if job.get("kind") not in (None, "generation"):
            continue
        run_id = safe_run_id(
            job.get("job_id", job.get("id", job.get("variant")))
        )
        if job.get("state") != "complete" or int(job.get("returncode", 1)) != 0:
            raise ManifestError(f"{run_id}: source job is not complete and successful")
        raw_videos = job.get("videos")
        if isinstance(raw_videos, list) and raw_videos:
            videos = [_video_spec(item, base, {}) for item in raw_videos]
        elif job.get("output_dir") is not None:
            videos = [
                VideoSpec(path=path)
                for path in discover_videos(
                    resolve_path(str(job["output_dir"]), base), "rank*-*_*.mp4", False
                )
            ]
        else:
            raise ManifestError(f"{run_id}: completed job has no videos or output_dir")
        metadata = {
            key: job[key]
            for key in (
                "backbone",
                "method",
                "duration_seconds",
                "seed",
                "rank_group",
                "row",
                "column",
                "strategy",
                "matrix_id",
                "backbone_id",
                "method_id",
                "duration_id",
            )
            if key in job
        }
        if "backbone" not in metadata and "backbone_id" in metadata:
            metadata["backbone"] = metadata["backbone_id"]
        if "method" not in metadata and "method_id" in metadata:
            metadata["method"] = metadata["method_id"]
        if "duration_seconds" not in metadata and "duration_id" in metadata:
            duration_match = re.fullmatch(r"([0-9]+)s", str(metadata["duration_id"]))
            if duration_match:
                metadata["duration_seconds"] = int(duration_match.group(1))
        runs.append(
            RunSpec(
                run_id=run_id,
                videos=tuple(videos),
                expected_video_count=int(job.get("expected_videos", len(videos))),
                metadata=metadata,
            )
        )
    if not runs:
        raise ManifestError("suite status has no video-generation jobs to evaluate")
    return runs


def _matrix_runs(payload: Mapping[str, Any], base: Path) -> list[RunSpec]:
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ManifestError("matrix manifest requires a non-empty 'prompts' list")
    grouped: dict[str, dict[str, Any]] = {}
    for prompt in prompts:
        if not isinstance(prompt, Mapping):
            raise ManifestError(f"matrix prompt entry must be an object: {prompt!r}")
        prompt_text = None if prompt.get("text") is None else str(prompt["text"])
        sources = prompt.get("sources")
        if not isinstance(sources, list):
            raise ManifestError("each matrix prompt must contain a 'sources' list")
        for source in sources:
            if not isinstance(source, Mapping) or "path" not in source:
                raise ManifestError(f"invalid matrix source: {source!r}")
            raw_id = source.get("variant") or "_".join(
                str(source[key])
                for key in ("backbone", "strategy", "method")
                if source.get(key) is not None
            )
            run_id = safe_run_id(raw_id)
            group = grouped.setdefault(
                run_id,
                {
                    "videos": [],
                    "metadata": {
                        key: source[key]
                        for key in ("backbone", "strategy", "method", "duration_seconds", "seed")
                        if key in source
                    },
                },
            )
            group["videos"].append(
                VideoSpec(
                    path=resolve_path(str(source["path"]), base),
                    prompt=prompt_text,
                    video_id=None if prompt.get("id") is None else str(prompt["id"]),
                )
            )
    return [
        RunSpec(
            run_id=run_id,
            videos=tuple(group["videos"]),
            expected_video_count=len(prompts),
            metadata=group["metadata"],
        )
        for run_id, group in sorted(grouped.items())
    ]


def load_suite(source: Path) -> SuiteSpec:
    manifest_path, payload = locate_manifest(source)
    base = (manifest_path.parent if manifest_path else source).resolve()
    if isinstance(payload.get("runs"), list):
        runs = _canonical_runs(payload, base)
    elif isinstance(payload.get("jobs"), list):
        runs = _status_runs(payload, base)
    elif isinstance(payload.get("prompts"), list):
        runs = _matrix_runs(payload, base)
    else:
        raise ManifestError(
            "unsupported manifest: expected 'runs', completed 'jobs', or matrix 'prompts'"
        )
    seen: set[str] = set()
    for run in runs:
        if run.run_id in seen:
            raise ManifestError(f"duplicate run id: {run.run_id}")
        seen.add(run.run_id)
        validate_run_inventory(run)
    output_value = payload.get("evaluation_output_root")
    output_root = None if output_value is None else resolve_path(str(output_value), base)
    vbench = payload.get("vbench", {})
    if not isinstance(vbench, Mapping):
        raise ManifestError("manifest 'vbench' field must be an object")
    return SuiteSpec(
        source=(manifest_path or source).resolve(),
        runs=tuple(runs),
        output_root=output_root,
        vbench=dict(vbench),
    )


def load_vbench_config(path: Path) -> tuple[dict[str, Any], Path]:
    """Load machine-specific evaluator assets separately from video results."""
    resolved = path.resolve()
    payload = load_mapping(resolved)
    value = payload.get("vbench", payload)
    if not isinstance(value, Mapping):
        raise ManifestError("external VBench config must be an object")
    return dict(value), resolved.parent


def validate_run_inventory(run: RunSpec) -> None:
    if run.expected_video_count <= 0:
        raise ManifestError(f"{run.run_id}: expected_video_count must be positive")
    if len(run.videos) != run.expected_video_count:
        raise ManifestError(
            f"{run.run_id}: expected {run.expected_video_count} videos, "
            f"found {len(run.videos)}"
        )
    resolved_paths: set[Path] = set()
    video_ids: set[str] = set()
    for video in run.videos:
        path = video.path.resolve()
        if not path.is_file():
            raise ManifestError(f"{run.run_id}: video does not exist: {path}")
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ManifestError(
                f"{run.run_id}: VBench-Long preprocessing does not accept {path.suffix}: {path}"
            )
        if path.stat().st_size <= 0:
            raise ManifestError(f"{run.run_id}: empty video: {path}")
        if path in resolved_paths:
            raise ManifestError(f"{run.run_id}: duplicate video path: {path}")
        resolved_paths.add(path)
        if video.video_id is not None:
            if video.video_id in video_ids:
                raise ManifestError(f"{run.run_id}: duplicate video id: {video.video_id}")
            video_ids.add(video.video_id)


def _git_output(root: Path, args: Sequence[str]) -> str:
    process = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout).strip()
        raise AssetError(f"git {' '.join(args)} failed in {root}: {detail}")
    return process.stdout.strip()


def _normalize_required_assets(
    raw_assets: Any, base: Path
) -> tuple[Mapping[str, Any], ...]:
    if raw_assets is None:
        return ()
    if not isinstance(raw_assets, list):
        raise AssetError("vbench.required_assets must be a list")
    assets: list[Mapping[str, Any]] = []
    for raw in raw_assets:
        item = {"path": raw} if isinstance(raw, str) else raw
        if not isinstance(item, Mapping) or item.get("path") is None:
            raise AssetError(f"invalid required asset entry: {raw!r}")
        path = resolve_path(str(item["path"]), base)
        if not path.exists():
            raise AssetError(f"required VBench model asset is missing: {path}")
        if path.is_file() and path.stat().st_size <= 0:
            raise AssetError(f"required VBench model asset is empty: {path}")
        expected_sha = item.get("sha256")
        actual_sha = sha256_file(path) if path.is_file() else None
        if expected_sha and actual_sha != str(expected_sha).lower():
            raise AssetError(
                f"asset SHA-256 mismatch for {path}: expected {expected_sha}, got {actual_sha}"
            )
        record: dict[str, Any] = {
            "path": str(path),
            "kind": "directory" if path.is_dir() else "file",
            "bytes": None if path.is_dir() else path.stat().st_size,
            "sha256": actual_sha,
        }
        expected_git_revision = item.get("git_revision")
        expected_git_remote = item.get("git_remote")
        if path.is_dir() and not expected_git_revision:
            raise AssetError(
                f"required directory asset must pin git_revision for exact identity: {path}"
            )
        if path.is_dir() and (expected_git_revision or expected_git_remote):
            if not (path / ".git").exists():
                raise AssetError(f"required source asset is not a Git checkout: {path}")
            git_revision = _git_output(path, ["rev-parse", "HEAD"])
            git_remote = _git_output(path, ["remote", "get-url", "origin"])
            git_dirty = bool(
                _git_output(path, ["status", "--porcelain", "--untracked-files=no"])
            )
            if expected_git_revision and git_revision != str(expected_git_revision):
                raise AssetError(
                    f"source asset revision mismatch for {path}: "
                    f"expected {expected_git_revision}, got {git_revision}"
                )
            normalized_remote = git_remote.replace(":", "/")
            if expected_git_remote and str(expected_git_remote).lower() not in normalized_remote.lower():
                raise AssetError(
                    f"source asset remote mismatch for {path}: "
                    f"expected {expected_git_remote}, got {git_remote}"
                )
            if git_dirty:
                raise AssetError(f"required source asset has tracked modifications: {path}")
            record.update(
                git_revision=git_revision,
                git_remote=git_remote,
                git_dirty=git_dirty,
            )
        assets.append(record)
    return tuple(assets)


def inspect_vbench_source(
    root: Path,
    *,
    expected_revision: str,
    required_assets: Any,
    asset_base: Path,
    allow_unverified: bool = False,
    allow_dirty: bool = False,
    allow_unlisted_model_assets: bool = False,
) -> VBenchProvenance:
    root = root.resolve()
    if not root.is_dir():
        raise AssetError(f"VBench root is not a directory: {root}")
    missing = [str(root / item) for item in REQUIRED_VBENCH_FILES if not (root / item).is_file()]
    if missing:
        raise AssetError("official VBench source is incomplete; missing:\n  " + "\n  ".join(missing))
    source_hashes = {
        item: sha256_file(root / item)
        for item in REQUIRED_VBENCH_FILES
    }
    git_dir = root / ".git"
    if git_dir.exists():
        revision = _git_output(root, ["rev-parse", "HEAD"])
        remote = _git_output(root, ["remote", "get-url", "origin"])
        dirty = bool(_git_output(root, ["status", "--porcelain", "--untracked-files=no"]))
        normalized_remote = remote.replace(":", "/")
        if OFFICIAL_VBENCH_REMOTE.lower() not in normalized_remote.lower() and not allow_unverified:
            raise AssetError(f"VBench origin is not the official repository: {remote}")
        if expected_revision and not revision.startswith(expected_revision) and not expected_revision.startswith(revision):
            raise AssetError(
                f"VBench revision mismatch: expected {expected_revision}, got {revision}"
            )
        if dirty and not allow_dirty:
            raise AssetError("VBench has tracked local modifications; use a clean official checkout")
    else:
        if not allow_unverified:
            raise AssetError(
                "VBench root has no .git metadata, so official origin/revision cannot be verified"
            )
        revision = "unverified-source-tree"
        remote = "unverified"
        dirty = False
    assets = _normalize_required_assets(required_assets, asset_base)
    if not assets and not allow_unlisted_model_assets:
        raise AssetError(
            "manifest vbench.required_assets is empty; list every local model/cache asset "
            "or explicitly pass --allow-unlisted-model-assets"
        )
    return VBenchProvenance(
        root=root,
        revision=revision,
        remote=remote,
        dirty=dirty,
        source_sha256=source_hashes,
        required_assets=assets,
    )


def _runtime_identity_hash(payload: Mapping[str, Any]) -> str:
    identity = dict(payload)
    identity.pop("identity_sha256", None)
    return canonical_hash(identity)


def validate_runtime_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        identity = json.loads(json.dumps(payload, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise AssetError(f"runtime identity is not JSON serializable: {exc}") from exc
    if not isinstance(identity, dict):
        raise AssetError("runtime identity must be an object")
    python = identity.get("python")
    packages = identity.get("packages")
    cuda = identity.get("cuda")
    binaries = identity.get("system_binaries")
    if not isinstance(python, dict):
        raise AssetError("runtime identity has no Python identity")
    for key in ("executable", "version", "implementation", "bytes", "sha256"):
        if python.get(key) in (None, ""):
            raise AssetError(f"runtime Python identity is missing {key}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(python["sha256"])):
        raise AssetError("runtime Python executable SHA-256 is malformed")
    if not isinstance(packages, dict) or set(packages) != set(RUNTIME_PACKAGE_MODULES):
        raise AssetError(
            "runtime package identity must contain exactly "
            + repr(sorted(RUNTIME_PACKAGE_MODULES))
        )
    for name, package in packages.items():
        if not isinstance(package, dict) or not package.get("module"):
            raise AssetError(f"runtime package identity is malformed for {name}")
        if package.get("module_version") is None and package.get("distribution_version") is None:
            raise AssetError(f"runtime package {name} exposes no version")
    if not isinstance(cuda, dict):
        raise AssetError("runtime identity has no CUDA identity")
    for key in ("torch_cuda_build", "cudnn_version", "available", "device_count"):
        if key not in cuda:
            raise AssetError(f"runtime CUDA identity is missing {key}")
    if not isinstance(binaries, dict) or set(binaries) != {"ffmpeg", "ffprobe"}:
        raise AssetError("runtime identity must contain ffmpeg and ffprobe identities")
    for name, binary in binaries.items():
        if not isinstance(binary, dict):
            raise AssetError(f"runtime binary identity is malformed for {name}")
        for key in ("path", "version", "bytes", "sha256"):
            if binary.get(key) in (None, ""):
                raise AssetError(f"runtime binary {name} is missing {key}")
    expected_hash = _runtime_identity_hash(identity)
    declared_hash = identity.get("identity_sha256")
    if declared_hash is not None and declared_hash != expected_hash:
        raise AssetError(
            "runtime identity hash mismatch: "
            f"declared {declared_hash}, recomputed {expected_hash}"
        )
    identity["identity_sha256"] = expected_hash
    return identity


def _binary_runtime_identity(name: str) -> dict[str, Any]:
    executable = shutil.which(name)
    if executable is None:
        raise AssetError(f"VBench-Long system dependency is missing: {name}")
    path = Path(executable).resolve()
    process = subprocess.run(
        [str(path), "-version"],
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout).strip()
        raise AssetError(f"could not identify {name} runtime: {detail}")
    first_line = next(
        (line.strip() for line in process.stdout.splitlines() if line.strip()), ""
    )
    if not first_line:
        raise AssetError(f"could not identify {name} runtime version")
    return {
        "path": str(path),
        "version": first_line,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def preflight_python_environment(
    python: str, vbench_root: Path, *, require_cuda: bool
) -> dict[str, Any]:
    if shutil.which(python) is None and not Path(python).is_file():
        raise AssetError(f"Python executable not found: {python}")
    binary_identity = {
        name: _binary_runtime_identity(name) for name in ("ffmpeg", "ffprobe")
    }
    modules = [
        "torch",
        "torchvision",
        "cv2",
        "decord",
        "scenedetect",
        "vbench",
        "vbench2_beta_long",
        *(f"vbench2_beta_long.{metric}" for metric in VBENCH_LONG_METRICS),
    ]
    probe = (
        "import hashlib, importlib, importlib.metadata, json, os, platform, sys\n"
        f"sys.path.insert(0, {str(vbench_root)!r})\n"
        f"mods = {modules!r}\n"
        "errors = {}\n"
        "for name in mods:\n"
        "    try: importlib.import_module(name)\n"
        "    except Exception as exc: errors[name] = f'{type(exc).__name__}: {exc}'\n"
        "if errors:\n"
        "    print(json.dumps(errors, indent=2), file=sys.stderr); raise SystemExit(31)\n"
        "import torch\n"
        f"if {require_cuda!r} and not torch.cuda.is_available():\n"
        "    print('torch.cuda.is_available() is false', file=sys.stderr); raise SystemExit(32)\n"
        f"package_specs = {dict(RUNTIME_PACKAGE_MODULES)!r}\n"
        "packages = {}\n"
        "for label, candidates in package_specs.items():\n"
        "    module = importlib.import_module(candidates[0])\n"
        "    module_version = getattr(module, '__version__', None)\n"
        "    distribution_version = None\n"
        "    distribution_name = None\n"
        "    for candidate in candidates:\n"
        "        try:\n"
        "            distribution_version = importlib.metadata.version(candidate)\n"
        "            distribution_name = candidate\n"
        "            break\n"
        "        except importlib.metadata.PackageNotFoundError:\n"
        "            pass\n"
        "    module_file = getattr(module, '__file__', None)\n"
        "    module_sha256 = None\n"
        "    if module_file and os.path.isfile(module_file):\n"
        "        digest = hashlib.sha256()\n"
        "        with open(module_file, 'rb') as handle:\n"
        "            for chunk in iter(lambda: handle.read(1024 * 1024), b''):\n"
        "                digest.update(chunk)\n"
        "        module_sha256 = digest.hexdigest()\n"
        "    packages[label] = {\n"
        "        'module': candidates[0],\n"
        "        'module_version': None if module_version is None else str(module_version),\n"
        "        'distribution': distribution_name,\n"
        "        'distribution_version': distribution_version,\n"
        "        'module_file': None if module_file is None else os.path.realpath(module_file),\n"
        "        'module_sha256': module_sha256,\n"
        "    }\n"
        "devices = []\n"
        "if torch.cuda.is_available():\n"
        "    for index in range(torch.cuda.device_count()):\n"
        "        devices.append({\n"
        "            'index': index,\n"
        "            'name': torch.cuda.get_device_name(index),\n"
        "            'capability': list(torch.cuda.get_device_capability(index)),\n"
        "        })\n"
        "identity = {\n"
        "    'python': {\n"
        "        'executable': os.path.realpath(sys.executable),\n"
        "        'version': sys.version,\n"
        "        'implementation': platform.python_implementation(),\n"
        "    },\n"
        "    'packages': packages,\n"
        "    'cuda': {\n"
        "        'torch_cuda_build': torch.version.cuda,\n"
        "        'cudnn_version': torch.backends.cudnn.version(),\n"
        "        'available': bool(torch.cuda.is_available()),\n"
        "        'device_count': int(torch.cuda.device_count()),\n"
        "        'devices': devices,\n"
        "    },\n"
        "}\n"
        "print('__VBENCH_RUNTIME_IDENTITY__' + json.dumps(identity, sort_keys=True))\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(vbench_root), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    process = subprocess.run(
        [python, "-c", probe],
        cwd=vbench_root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout).strip()
        raise AssetError(
            f"VBench-Long Python/CUDA preflight failed with {python}:\n{detail}"
        )
    marker = "__VBENCH_RUNTIME_IDENTITY__"
    identity_line = next(
        (line[len(marker) :] for line in process.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    if identity_line is None:
        raise AssetError("VBench-Long runtime probe did not emit a runtime identity")
    try:
        identity = json.loads(identity_line)
    except json.JSONDecodeError as exc:
        raise AssetError(f"invalid VBench-Long runtime identity: {exc}") from exc
    python_path = Path(str(identity.get("python", {}).get("executable", ""))).resolve()
    if not python_path.is_file():
        raise AssetError(f"runtime Python executable is missing: {python_path}")
    identity["python"].update(
        {
            "bytes": python_path.stat().st_size,
            "sha256": sha256_file(python_path),
        }
    )
    identity["system_binaries"] = binary_identity
    return validate_runtime_identity(identity)


def inventory_run(run: RunSpec, *, hash_inputs: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, video in enumerate(run.videos):
        path = video.path.resolve()
        stat = path.stat()
        records.append(
            {
                "index": index,
                "video_id": video.video_id,
                "prompt": video.prompt,
                "source_path": str(path),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha256_file(path) if hash_inputs else None,
            }
        )
    return records


def evaluator_settings(vbench_config: Mapping[str, Any]) -> dict[str, Any]:
    settings = {
        "mode": "long_custom_input",
        "dev_flag": bool(vbench_config.get("dev_flag", True)),
        "use_semantic_splitting": bool(vbench_config.get("use_semantic_splitting", False)),
        "load_ckpt_from_local": bool(vbench_config.get("load_ckpt_from_local", True)),
        "imaging_quality_preprocessing_mode": str(
            vbench_config.get("imaging_quality_preprocessing_mode", "longer")
        ),
        "stage_mode": str(vbench_config.get("stage_mode", "symlink")),
        "offline": bool(vbench_config.get("offline", True)),
        "nvidia_tf32_override": str(
            vbench_config.get("nvidia_tf32_override", "0")
        ),
        "deterministic_algorithms": bool(
            vbench_config.get("deterministic_algorithms", True)
        ),
        "cublas_workspace_config": str(
            vbench_config.get("cublas_workspace_config", ":4096:8")
        ),
        "python_hash_seed": str(vbench_config.get("python_hash_seed", "0")),
    }
    if settings["nvidia_tf32_override"] not in {"0", "1"}:
        raise AssetError("vbench.nvidia_tf32_override must be '0' or '1'")
    if settings["cublas_workspace_config"] not in {":16:8", ":4096:8"}:
        raise AssetError(
            "vbench.cublas_workspace_config must be ':16:8' or ':4096:8'"
        )
    if not settings["python_hash_seed"].isdigit():
        raise AssetError("vbench.python_hash_seed must be a non-negative integer")
    if settings["offline"]:
        if not OFFLINE_ADAPTER_PATH.is_file():
            raise AssetError(
                f"offline VBench adapter is missing: {OFFLINE_ADAPTER_PATH}"
            )
        settings["offline_adapter"] = {
            "name": OFFLINE_ADAPTER_PATH.name,
            "sha256": sha256_file(OFFLINE_ADAPTER_PATH),
        }
        fast_motion = settings.get("fast_motion")
        if isinstance(fast_motion, Mapping) and fast_motion.get("enabled"):
            if not FAST_MOTION_PATH.is_file():
                raise AssetError(
                    f"fast VBench motion adapter is missing: {FAST_MOTION_PATH}"
                )
            settings["fast_motion"] = {
                **dict(fast_motion),
                "implementation": {
                    "name": FAST_MOTION_PATH.name,
                    "sha256": sha256_file(FAST_MOTION_PATH),
                },
            }
    return settings


def evaluator_identity(
    provenance: VBenchProvenance, runtime_identity: Mapping[str, Any]
) -> dict[str, Any]:
    normalized_runtime = validate_runtime_identity(runtime_identity)
    required_assets = [dict(asset) for asset in provenance.required_assets]
    for asset in required_assets:
        if asset.get("kind") == "file" and not re.fullmatch(
            r"[0-9a-f]{64}", str(asset.get("sha256", ""))
        ):
            raise AssetError(
                f"required file asset has no exact SHA-256 identity: {asset.get('path')}"
            )
        if asset.get("kind") == "directory" and not asset.get("git_revision"):
            raise AssetError(
                f"required directory asset has no exact Git identity: {asset.get('path')}"
            )
    return {
        "vbench_root": str(provenance.root),
        "vbench_revision": provenance.revision,
        "vbench_remote": provenance.remote,
        "vbench_dirty": provenance.dirty,
        "vbench_source_sha256": dict(provenance.source_sha256),
        "required_assets": required_assets,
        "required_assets_sha256": canonical_hash(required_assets),
        "runtime_identity": normalized_runtime,
        "runtime_identity_sha256": normalized_runtime["identity_sha256"],
    }


def build_fingerprint(
    run: RunSpec,
    inventory: Sequence[Mapping[str, Any]],
    provenance: VBenchProvenance,
    settings: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
) -> str:
    identity = evaluator_identity(provenance, runtime_identity)
    return canonical_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run.run_id,
            "metadata": dict(run.metadata),
            "videos": list(inventory),
            "metrics": list(VBENCH_LONG_METRICS),
            "evaluator_identity": identity,
            "settings": dict(settings),
        }
    )


def stage_videos(
    run_dir: Path,
    inventory: Sequence[Mapping[str, Any]],
    *,
    fingerprint: str,
    mode: str,
) -> tuple[Path, Path]:
    if mode not in {"symlink", "hardlink", "copy"}:
        raise ManifestError(f"unsupported vbench.stage_mode: {mode}")
    stage_root = run_dir / "staged_inputs" / fingerprint[:16]
    video_dir = stage_root / "videos"
    manifest_path = stage_root / "input_manifest.json"
    expected_manifest = {
        "schema_version": SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "stage_mode": mode,
        "videos": [],
    }
    for record in inventory:
        source = Path(str(record["source_path"]))
        # VBench-Long appends ``_<clip-index>`` and later recovers the source
        # identity with ``basename.split('_')[0]``.  An underscore in our source
        # stem would therefore collapse multiple long videos into one result.
        # The upstream splitter removes only a literal ``.mp4`` suffix when it
        # builds clip folder names.  Use an MP4 alias even for accepted MOV/AVI
        # inputs so all three formats retain the same stable source identity.
        staged_name = f"sample{int(record['index']):06d}.mp4"
        expected_manifest["videos"].append({**record, "staged_name": staged_name})
    if manifest_path.is_file():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current != expected_manifest:
            raise EvaluationError(f"staged input manifest changed unexpectedly: {manifest_path}")
        for record in expected_manifest["videos"]:
            if not (video_dir / record["staged_name"]).exists():
                raise EvaluationError(f"staged video is missing: {video_dir / record['staged_name']}")
        return video_dir, manifest_path
    if stage_root.exists():
        # A process may have stopped between creating links and atomically writing
        # input_manifest.json.  This directory is fingerprint-scoped generated
        # state, so rebuilding it cannot touch the source videos.
        shutil.rmtree(stage_root)
    video_dir.mkdir(parents=True, exist_ok=False)
    for record in expected_manifest["videos"]:
        source = Path(str(record["source_path"]))
        destination = video_dir / str(record["staged_name"])
        if mode == "symlink":
            destination.symlink_to(source)
        elif mode == "hardlink":
            os.link(source, destination)
        else:
            shutil.copy2(source, destination)
    atomic_write_json(manifest_path, expected_manifest)
    return video_dir, manifest_path


def verify_staged_videos(
    video_dir: Path, inventory: Sequence[Mapping[str, Any]]
) -> str:
    bound: list[dict[str, Any]] = []
    for record in inventory:
        index = int(record["index"])
        staged_name = f"sample{index:06d}.mp4"
        staged = video_dir / staged_name
        if not staged.is_file():
            raise EvaluationError(f"staged VBench input is missing: {staged}")
        expected_bytes = int(record["bytes"])
        actual_bytes = staged.stat().st_size
        if actual_bytes != expected_bytes:
            raise EvaluationError(
                f"staged VBench input size changed for {staged}: "
                f"expected {expected_bytes}, found {actual_bytes}"
            )
        expected_sha256 = record.get("sha256")
        actual_sha256 = None
        if expected_sha256 is not None:
            actual_sha256 = sha256_file(staged)
            if actual_sha256 != expected_sha256:
                raise EvaluationError(
                    f"staged VBench input SHA-256 changed for {staged}: "
                    f"expected {expected_sha256}, found {actual_sha256}"
                )
        bound.append(
            {
                "index": index,
                "staged_name": staged_name,
                "bytes": actual_bytes,
                "sha256": actual_sha256,
            }
        )
    return canonical_hash(bound)


def build_evaluator_command(
    *,
    python: str,
    provenance: VBenchProvenance,
    input_dir: Path,
    raw_output_dir: Path,
    settings: Mapping[str, Any],
    metrics: Sequence[str] = VBENCH_LONG_METRICS,
    skip_preprocess: bool = False,
    split_manifest_sha256: str | None = None,
) -> list[str]:
    selected_metrics = tuple(metrics)
    if (
        not selected_metrics
        or len(set(selected_metrics)) != len(selected_metrics)
        or any(metric not in VBENCH_LONG_METRICS for metric in selected_metrics)
    ):
        raise ValueError(f"invalid VBench metric selection: {selected_metrics}")
    if skip_preprocess != (split_manifest_sha256 is not None):
        raise ValueError(
            "skip_preprocess and split_manifest_sha256 must be provided together"
        )
    evaluator_args = [
        "--videos_path",
        str(input_dir),
        "--dimension",
        *selected_metrics,
        "--mode",
        "long_custom_input",
        "--output_path",
        str(raw_output_dir),
        "--full_json_dir",
        str(provenance.root / "vbench2_beta_long" / "VBench_full_info.json"),
        "--imaging_quality_preprocessing_mode",
        str(settings["imaging_quality_preprocessing_mode"]),
    ]
    if settings["dev_flag"]:
        evaluator_args.append("--dev_flag")
    if settings["use_semantic_splitting"]:
        evaluator_args.append("--use_semantic_splitting")
    if settings["load_ckpt_from_local"]:
        evaluator_args.extend(["--load_ckpt_from_local", "True"])
    eval_script = provenance.root / "vbench2_beta_long" / "eval_long.py"
    if not settings["offline"]:
        return [python, str(eval_script), *evaluator_args]

    repositories = [
        Path(str(asset["path"]))
        for asset in provenance.required_assets
        if asset.get("kind") == "directory"
        and DINOV2_REMOTE
        in str(asset.get("git_remote", "")).replace(":", "/").lower()
    ]
    if len(repositories) != 1:
        raise AssetError(
            "offline VBench evaluation requires exactly one pinned DINOv2 repository"
        )
    fast_motion = settings.get("fast_motion")
    fast_motion_args: list[str] = []
    if isinstance(fast_motion, Mapping) and fast_motion.get("enabled"):
        public_config = {
            key: value
            for key, value in fast_motion.items()
            if key not in {"enabled", "implementation"}
        }
        fast_motion_args = [
            "--fast-motion-config-json",
            json.dumps(
                public_config,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "--fast-stats-dir",
            str(raw_output_dir),
        ]
    fast_perceptual = settings.get("fast_perceptual")
    fast_perceptual_args: list[str] = []
    if isinstance(fast_perceptual, Mapping) and fast_perceptual.get("enabled"):
        public_config = {
            key: value
            for key, value in fast_perceptual.items()
            if key not in {"enabled", "implementation"}
        }
        fast_perceptual_args = [
            "--fast-perceptual-config-json",
            json.dumps(
                public_config,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "--fast-perceptual-stats-dir",
            str(raw_output_dir),
        ]
    return [
        python,
        str(OFFLINE_ADAPTER_PATH),
        "--eval-script",
        str(eval_script),
        "--dinov2-repo",
        str(repositories[0]),
        *(
            ["--skip-preprocess", str(input_dir)]
            if skip_preprocess
            else []
        ),
        *(
            ["--split-manifest-sha256", str(split_manifest_sha256)]
            if split_manifest_sha256 is not None
            else []
        ),
        *(["--deterministic"] if settings["deterministic_algorithms"] else []),
        *fast_motion_args,
        *fast_perceptual_args,
        "--",
        *evaluator_args,
    ]


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    return None


def extract_metric_score(metric: str, payload: Any) -> float:
    direct = _numeric(payload)
    if direct is not None:
        score = direct
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)) and payload:
        score_value = _numeric(payload[0])
        if score_value is None:
            raise ResultError(f"{metric}: result sequence does not start with a finite score")
        score = score_value
    elif isinstance(payload, Mapping):
        score = None
        for key in ("score", "all_results", metric):
            score_value = _numeric(payload.get(key))
            if score_value is not None:
                score = score_value
                break
        if score is None:
            raise ResultError(f"{metric}: result object has no recognized finite score")
    else:
        raise ResultError(f"{metric}: unsupported result payload: {type(payload).__name__}")
    if score < 0.0 or score > 1.0:
        raise ResultError(f"{metric}: normalized VBench score is outside [0, 1]: {score}")
    return score


def _validate_metric_result_shape(
    metric: str, payload: Any, expected_video_count: int | None
) -> list[Any]:
    if not isinstance(payload, list) or len(payload) < 2:
        raise ResultError(
            f"{metric}: official VBench-Long result must be a JSON list "
            "[score, detailed_results, ...]"
        )
    detailed = payload[1]
    if not isinstance(detailed, list) or not detailed:
        raise ResultError(f"{metric}: official detailed_results is empty or malformed")
    rule = METRIC_AGGREGATION_RULES[metric]
    per_video_index = int(rule["per_video_list_index"])
    if per_video_index == 1:
        per_video = detailed
    else:
        if len(payload) <= per_video_index or not isinstance(payload[per_video_index], list) or not payload[per_video_index]:
            raise ResultError(
                f"{metric}: official long-video aggregate list is empty or missing"
            )
        per_video = payload[per_video_index]
    if expected_video_count is not None and len(per_video) != expected_video_count:
        raise ResultError(
            f"{metric}: expected {expected_video_count} per-video results, "
            f"found {len(per_video)}"
        )
    return per_video


def _result_video_stem(value: Any, metric: str, index: int) -> str:
    if not isinstance(value, Mapping):
        raise ResultError(f"{metric}: per-video entry {index} is not an object")
    path_value = value.get("video_path")
    if not isinstance(path_value, str) or not path_value:
        raise ResultError(f"{metric}: per-video entry {index} has no video_path")
    suffix = Path(path_value).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise ResultError(
            f"{metric}: per-video entry {index} has unsupported video path {path_value!r}"
        )
    return Path(path_value).stem


def _per_video_score(value: Any, metric: str, index: int) -> float:
    assert isinstance(value, Mapping)
    score = value.get("video_results")
    if isinstance(score, bool):
        numeric = float(score)
    else:
        numeric = _numeric(score)
    if numeric is None:
        raise ResultError(f"{metric}: per-video entry {index} has no finite video_results")
    if metric != "imaging_quality" and not 0.0 <= numeric <= 1.0:
        raise ResultError(
            f"{metric}: per-video score is outside [0, 1] for entry {index}: {numeric}"
        )
    return numeric


def _bind_result_entry_to_clip(
    value: Any,
    metric: str,
    index: int,
    expected_clip_bindings: Mapping[str, str],
) -> tuple[str, str]:
    if not isinstance(value, Mapping):
        raise ResultError(f"{metric}: segment entry {index} is not an object")
    path_value = value.get("video_path")
    if not isinstance(path_value, str) or not path_value:
        raise ResultError(f"{metric}: segment entry {index} has no video_path")
    candidate = Path(path_value).resolve()
    # VBench-Long's clip2clip paths append the original long-video name to a
    # directory whose name itself ends in .mp4. Walk upward so both that form
    # and the direct split-clip paths bind to the exact full-info inventory.
    while True:
        candidate_text = str(candidate)
        staged_stem = expected_clip_bindings.get(candidate_text)
        if staged_stem is not None:
            return candidate_text, staged_stem
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    raise ResultError(
        f"{metric}: segment result is not bound by official full-info: {path_value}"
    )


def _recompute_metric_aggregate(
    metric: str, per_video_scores: Sequence[float]
) -> float:
    if not per_video_scores:
        raise ResultError(f"{metric}: cannot aggregate an empty per-video list")
    aggregate = sum(per_video_scores) / len(per_video_scores)
    rule = str(METRIC_AGGREGATION_RULES[metric]["rule"])
    if rule == "arithmetic_mean_divided_by_100":
        aggregate /= 100.0
    elif rule != "arithmetic_mean":
        raise ResultError(f"{metric}: unsupported official aggregation rule {rule!r}")
    return aggregate


def _parse_official_result_payload(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultError(f"invalid official result JSON {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ResultError(f"official result root must be an object: {path}")
    missing = [metric for metric in VBENCH_LONG_METRICS if metric not in payload]
    extras = [key for key in payload if key not in VBENCH_LONG_METRICS]
    if missing or extras:
        raise ResultError(
            f"official result metric keys mismatch in {path}; missing={missing}, extras={extras}"
        )
    return payload


def validate_official_result_evidence(
    path: Path,
    expected_stems: Sequence[str],
    expected_clip_bindings: Mapping[str, str] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    payload = _parse_official_result_payload(path)
    if len(expected_stems) != len(set(expected_stems)):
        raise ResultError(f"expected staged video identities contain duplicates: {expected_stems}")
    expected_set = set(expected_stems)
    metrics: dict[str, dict[str, float]] = {}
    aggregate_checks: dict[str, Any] = {}
    for metric in VBENCH_LONG_METRICS:
        metric_payload = payload[metric]
        expected_result_count = (
            len(expected_clip_bindings)
            if expected_clip_bindings is not None
            else len(expected_stems)
        )
        per_video = _validate_metric_result_shape(
            metric, metric_payload, expected_result_count
        )
        official_score = extract_metric_score(metric, metric_payload)
        bindings: list[dict[str, Any]] = []
        observed: list[str] = []
        observed_clips: list[str] = []
        scores: list[float] = []
        for index, entry in enumerate(per_video):
            if expected_clip_bindings is None:
                stem = _result_video_stem(entry, metric, index)
                clip_path = str(entry["video_path"])
            else:
                clip_path, stem = _bind_result_entry_to_clip(
                    entry, metric, index, expected_clip_bindings
                )
            score = _per_video_score(entry, metric, index)
            observed.append(stem)
            observed_clips.append(clip_path)
            scores.append(score)
            bindings.append(
                {
                    "staged_stem": stem,
                    "clip_path": clip_path,
                    "video_results": score,
                }
            )
        if expected_clip_bindings is None:
            if len(observed) != len(set(observed)):
                raise ResultError(
                    f"{metric}: duplicate per-video identities in official detailed results: {observed}"
                )
            if set(observed) != expected_set or len(observed) != len(expected_stems):
                raise ResultError(
                    f"{metric}: official per-video identity coverage mismatch; "
                    f"expected={sorted(expected_set)}, observed={sorted(observed)}"
                )
        else:
            if len(observed_clips) != len(set(observed_clips)):
                raise ResultError(
                    f"{metric}: duplicate segment identities in official aggregate results"
                )
            if set(observed_clips) != set(expected_clip_bindings):
                missing = sorted(set(expected_clip_bindings) - set(observed_clips))
                extra = sorted(set(observed_clips) - set(expected_clip_bindings))
                raise ResultError(
                    f"{metric}: official segment coverage mismatch; "
                    f"missing={missing[:3]}, extra={extra[:3]}"
                )
            if set(observed) != expected_set:
                raise ResultError(
                    f"{metric}: official long-video coverage mismatch; "
                    f"expected={sorted(expected_set)}, observed={sorted(set(observed))}"
                )
        recomputed = _recompute_metric_aggregate(metric, scores)
        if not math.isclose(
            official_score,
            recomputed,
            rel_tol=0.0,
            abs_tol=AGGREGATE_ABS_TOLERANCE,
        ):
            raise ResultError(
                f"{metric}: official aggregate {official_score:.17g} disagrees with "
                f"independently recomputed {recomputed:.17g} using "
                f"{METRIC_AGGREGATION_RULES[metric]['rule']}"
            )
        sorted_bindings = sorted(
            bindings, key=lambda item: (item["staged_stem"], item["clip_path"])
        )
        if expected_clip_bindings is None:
            detailed_bindings = sorted_bindings
        else:
            detailed_entries = metric_payload[1]
            assert isinstance(detailed_entries, list)
            detailed_bindings = []
            observed_clip_paths: list[str] = []
            for detail_index, detail in enumerate(detailed_entries):
                clip_path, staged_stem = _bind_result_entry_to_clip(
                    detail, metric, detail_index, expected_clip_bindings
                )
                detail_score = _per_video_score(detail, metric, detail_index)
                observed_clip_paths.append(clip_path)
                detailed_bindings.append(
                    {
                        "staged_stem": staged_stem,
                        "clip_path": clip_path,
                        "video_results": detail_score,
                    }
                )
            if len(observed_clip_paths) != len(set(observed_clip_paths)):
                raise ResultError(
                    f"{metric}: duplicate clip identities in official detailed results"
                )
            if set(observed_clip_paths) != set(expected_clip_bindings):
                missing = sorted(set(expected_clip_bindings) - set(observed_clip_paths))
                extra = sorted(set(observed_clip_paths) - set(expected_clip_bindings))
                raise ResultError(
                    f"{metric}: detailed clip coverage mismatch; "
                    f"missing={missing[:3]}, extra={extra[:3]}"
                )
            detailed_bindings.sort(key=lambda item: item["clip_path"])
        aggregate_checks[metric] = {
            "rule": METRIC_AGGREGATION_RULES[metric]["rule"],
            "per_video_list_index": METRIC_AGGREGATION_RULES[metric][
                "per_video_list_index"
            ],
            "per_video_count": len(bindings),
            "long_video_count": len(set(observed)),
            "segment_count": len(observed_clips),
            "per_video_identity_sha256": canonical_hash(sorted_bindings),
            "detailed_entry_count": len(metric_payload[1]),
            "detailed_identity_sha256": canonical_hash(detailed_bindings),
            "official_raw": official_score,
            "recomputed_raw": recomputed,
            "absolute_error": abs(official_score - recomputed),
            "tolerance": AGGREGATE_ABS_TOLERANCE,
        }
        metrics[metric] = {"raw": official_score, "percent": official_score * 100.0}
    return metrics, aggregate_checks


def parse_official_result(
    path: Path, expected_video_count: int | None = None
) -> dict[str, dict[str, float]]:
    payload = _parse_official_result_payload(path)
    result: dict[str, dict[str, float]] = {}
    for metric in VBENCH_LONG_METRICS:
        _validate_metric_result_shape(metric, payload[metric], expected_video_count)
        score = extract_metric_score(metric, payload[metric])
        result[metric] = {"raw": score, "percent": score * 100.0}
    return result


def validate_official_full_info(
    path: Path,
    expected_stems: Sequence[str],
    staged_video_dir: Path | None = None,
) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultError(f"invalid official full-info JSON {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ResultError(f"official full-info root must be a list: {path}")
    observed: list[str] = []
    clip_count = 0
    bindings: list[dict[str, Any]] = []
    split_root = None
    if staged_video_dir is not None:
        staged_video_dir = staged_video_dir.resolve()
        split_root = (staged_video_dir / "split_clip").resolve()
        if not split_root.is_dir():
            raise ResultError(
                f"official full-info staging has no split_clip directory: {split_root}"
            )
    for index, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise ResultError(f"full-info entry {index} is not an object: {path}")
        prompt = entry.get("prompt_en")
        if not isinstance(prompt, str) or not prompt:
            raise ResultError(f"full-info entry {index} has no prompt_en: {path}")
        dimensions = entry.get("dimension")
        if (
            not isinstance(dimensions, list)
            or set(dimensions) != set(VBENCH_LONG_METRICS)
            or len(dimensions) != len(VBENCH_LONG_METRICS)
        ):
            raise ResultError(
                f"full-info entry {prompt!r} has wrong dimensions: {dimensions!r}"
            )
        videos = entry.get("video_list")
        if not isinstance(videos, list) or not videos:
            raise ResultError(f"full-info entry {prompt!r} has no evaluated clips")
        missing_clips = [str(item) for item in videos if not Path(str(item)).is_file()]
        if missing_clips:
            raise ResultError(
                f"full-info entry {prompt!r} references missing clips: {missing_clips[:3]}"
            )
        clip_paths = [str(Path(str(item)).resolve()) for item in videos]
        if split_root is not None and staged_video_dir is not None:
            staged_source = (staged_video_dir / f"{prompt}.mp4").resolve()
            if not staged_source.is_file():
                raise ResultError(
                    f"full-info entry {prompt!r} has no exact staged source {staged_source}"
                )
            for clip in map(Path, clip_paths):
                try:
                    relative = clip.relative_to(split_root)
                except ValueError as exc:
                    raise ResultError(
                        f"full-info clip for {prompt!r} escapes staged split_clip tree: {clip}"
                    ) from exc
                if len(relative.parts) < 2:
                    raise ResultError(
                        f"full-info clip for {prompt!r} has malformed staged path: {clip}"
                    )
                source_folder = relative.parts[0].split("-Scene", 1)[0]
                if source_folder != prompt:
                    raise ResultError(
                        f"full-info clip {clip} is bound to {source_folder!r}, not {prompt!r}"
                    )
        bindings.append(
            {
                "staged_stem": prompt,
                "staged_name": f"{prompt}.mp4",
                "clip_paths": sorted(clip_paths),
            }
        )
        observed.append(prompt)
        clip_count += len(videos)
    if len(observed) != len(set(observed)):
        raise ResultError(f"official full-info contains duplicate long-video ids: {observed}")
    if set(observed) != set(expected_stems) or len(observed) != len(expected_stems):
        raise ResultError(
            "official VBench-Long input coverage mismatch; "
            f"expected={sorted(expected_stems)}, observed={sorted(observed)}"
        )
    return {
        "long_video_count": len(observed),
        "clip_count": clip_count,
        "full_info_binding_sha256": canonical_hash(
            sorted(bindings, key=lambda item: item["staged_stem"])
        ),
    }


def load_official_clip_bindings(path: Path) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultError(f"invalid official full-info JSON {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ResultError(f"official full-info root must be a list: {path}")
    bindings: dict[str, str] = {}
    for index, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise ResultError(f"full-info entry {index} is not an object: {path}")
        prompt = entry.get("prompt_en")
        videos = entry.get("video_list")
        if not isinstance(prompt, str) or not isinstance(videos, list):
            raise ResultError(f"full-info entry {index} is malformed: {path}")
        for video in videos:
            clip_path = str(Path(str(video)).resolve())
            previous = bindings.setdefault(clip_path, prompt)
            if previous != prompt:
                raise ResultError(
                    f"full-info clip is assigned to multiple staged videos: {clip_path}"
                )
    return bindings


def _valid_result_candidates(
    raw_root: Path, expected_stems: Sequence[str]
) -> Iterable[
    tuple[
        Path,
        Path,
        dict[str, dict[str, float]],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
    ]
]:
    if not raw_root.is_dir():
        return []
    candidates: list[
        tuple[
            Path,
            Path,
            dict[str, dict[str, float]],
            dict[str, Any],
            dict[str, Any],
            dict[str, Any],
        ]
    ] = []
    for path in sorted(raw_root.glob("*/**/*_eval_results.json")):
        attempt_state = path.parent / "attempt.json"
        if not attempt_state.is_file():
            continue
        try:
            state = json.loads(attempt_state.read_text(encoding="utf-8"))
            repairable_segment_count_failure = bool(
                isinstance(state, dict)
                and state.get("status") == "failed"
                and int(state.get("returncode", -1)) == 0
                and re.search(
                    r"expected \d+ per-video results, found \d+",
                    str(state.get("error", "")),
                )
            )
            if (
                not isinstance(state, dict)
                or state.get("schema_version") != SCHEMA_VERSION
                or (
                    state.get("status") != "complete"
                    and not repairable_segment_count_failure
                )
                or int(state.get("returncode", -1)) != 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(state.get("fingerprint", "")))
            ):
                continue
            full_info_files = sorted(path.parent.glob("*_full_info.json"))
            if len(full_info_files) != 1:
                continue
        except (OSError, json.JSONDecodeError, ResultError):
            continue
        input_manifest = Path(str(state.get("input_manifest", "")))
        log_path = Path(str(state.get("log", "")))
        command = state.get("command")
        if (
            not input_manifest.is_file()
            or not log_path.is_file()
            or not isinstance(command, list)
            or not isinstance(state.get("evaluator_identity"), Mapping)
            or "--videos_path" not in command
            or "--dimension" not in command
            or "--mode" not in command
            or "--output_path" not in command
        ):
            continue
        if not repairable_segment_count_failure and (
            Path(str(state.get("official_result", ""))).resolve() != path.resolve()
            or Path(str(state.get("official_full_info", ""))).resolve()
            != full_info_files[0].resolve()
        ):
            continue
        try:
            videos_path = Path(command[command.index("--videos_path") + 1]).resolve()
            dimension_start = command.index("--dimension") + 1
            mode_index = command.index("--mode")
            dimensions = tuple(command[dimension_start:mode_index])
            mode = command[mode_index + 1]
            output_path = Path(command[command.index("--output_path") + 1]).resolve()
        except (IndexError, TypeError, ValueError):
            continue
        if (
            videos_path != (input_manifest.parent / "videos").resolve()
            or dimensions != VBENCH_LONG_METRICS
            or mode != "long_custom_input"
            or output_path != path.parent.resolve()
        ):
            continue
        try:
            coverage = validate_official_full_info(
                full_info_files[0], expected_stems, videos_path
            )
            clip_bindings = load_official_clip_bindings(full_info_files[0])
            metrics, aggregate_validation = validate_official_result_evidence(
                path, expected_stems, clip_bindings
            )
        except ResultError:
            continue
        if not repairable_segment_count_failure and (
            state.get("coverage") != coverage
            or state.get("aggregate_validation") != aggregate_validation
        ):
            continue
        candidates.append(
            (
                path,
                full_info_files[0],
                metrics,
                coverage,
                aggregate_validation,
                state,
            )
        )
    return candidates


def recover_completed_run(
    run_dir: Path, fingerprint: str, expected_stems: Sequence[str]
) -> dict[str, Any] | None:
    summary_path = run_dir / "run_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") == "complete" and summary.get("fingerprint") == fingerprint:
                metrics = summary.get("metrics", {})
                result_path = Path(str(summary.get("official_result", "")))
                full_info_path = Path(str(summary.get("official_full_info", "")))
                input_manifest = Path(str(summary.get("input_manifest", "")))
                coverage = validate_official_full_info(
                    full_info_path,
                    expected_stems,
                    input_manifest.parent / "videos",
                )
                clip_bindings = load_official_clip_bindings(full_info_path)
                parsed_metrics, aggregate_validation = validate_official_result_evidence(
                    result_path, expected_stems, clip_bindings
                )
                if (
                    all(metric in metrics for metric in VBENCH_LONG_METRICS)
                    and result_path.is_file()
                    and full_info_path.is_file()
                    and input_manifest.is_file()
                    and parsed_metrics == metrics
                    and summary.get("aggregate_validation") == aggregate_validation
                    and summary.get("coverage") == coverage
                    and isinstance(summary.get("evaluator_identity"), Mapping)
                ):
                    return summary
        except (OSError, json.JSONDecodeError, ResultError):
            pass
    recovered: list[
        tuple[
            Path,
            Path,
            dict[str, dict[str, float]],
            dict[str, Any],
            dict[str, Any],
            dict[str, Any],
        ]
    ] = []
    for (
        path,
        full_info_path,
        metrics,
        coverage,
        aggregate_validation,
        attempt,
    ) in _valid_result_candidates(
        run_dir / "raw", expected_stems
    ):
        if attempt.get("fingerprint") == fingerprint:
            recovered.append(
                (
                    path,
                    full_info_path,
                    metrics,
                    coverage,
                    aggregate_validation,
                    attempt,
                )
            )
    if not recovered:
        return None
    (
        result_path,
        full_info_path,
        metrics,
        coverage,
        aggregate_validation,
        attempt,
    ) = max(
        recovered, key=lambda item: item[0].stat().st_mtime_ns
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "recovered": True,
        "fingerprint": fingerprint,
        "official_result": str(result_path),
        "official_full_info": str(full_info_path),
        "raw_attempt_dir": str(result_path.parent),
        "log": str(attempt["log"]),
        "input_manifest": str(attempt["input_manifest"]),
        "coverage": coverage,
        "aggregate_validation": aggregate_validation,
        "metrics": metrics,
        "evaluator_identity": dict(attempt["evaluator_identity"]),
        "elapsed_seconds": attempt.get("elapsed_seconds"),
        "completed_at": utc_now(),
    }
    if attempt.get("status") != "complete":
        repaired_attempt = dict(attempt)
        repaired_attempt.pop("error", None)
        repaired_attempt.update(
            {
                "status": "complete",
                "official_result": str(result_path),
                "official_full_info": str(full_info_path),
                "coverage": coverage,
                "aggregate_validation": aggregate_validation,
                "recovered_after_segment_aggregation_fix": True,
            }
        )
        atomic_write_json(result_path.parent / "attempt.json", repaired_attempt)
    atomic_write_json(summary_path, summary)
    return summary


CommandRunner = Callable[..., subprocess.CompletedProcess[Any]]


def execute_run(
    run: RunSpec,
    *,
    output_root: Path,
    python: str,
    provenance: VBenchProvenance,
    settings: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
    hash_inputs: bool,
    resume: bool,
    command_runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    run_dir = output_root / "runs" / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    inventory = inventory_run(run, hash_inputs=hash_inputs)
    identity = evaluator_identity(provenance, runtime_identity)
    fingerprint = build_fingerprint(
        run, inventory, provenance, settings, runtime_identity
    )
    expected_stems = [f"sample{int(record['index']):06d}" for record in inventory]
    input_dir, input_manifest = stage_videos(
        run_dir,
        inventory,
        fingerprint=fingerprint,
        mode=str(settings["stage_mode"]),
    )
    staged_input_sha256 = verify_staged_videos(input_dir, inventory)
    if resume:
        recovered = recover_completed_run(run_dir, fingerprint, expected_stems)
        if recovered is not None:
            recovered.update(
                {
                    "run_id": run.run_id,
                    "metadata": dict(run.metadata),
                    "video_count": len(inventory),
                    "resumed": True,
                    "input_manifest": str(input_manifest),
                    "staged_input_sha256": staged_input_sha256,
                    "evaluator_identity": identity,
                }
            )
            atomic_write_json(run_dir / "run_summary.json", recovered)
            return recovered
    attempt_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    attempt_dir = run_dir / "raw" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "logs" / f"{attempt_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_evaluator_command(
        python=python,
        provenance=provenance,
        input_dir=input_dir,
        raw_output_dir=attempt_dir,
        settings=settings,
    )
    attempt = {
        "schema_version": SCHEMA_VERSION,
        "attempt_id": attempt_id,
        "status": "running",
        "fingerprint": fingerprint,
        "command": command,
        "input_manifest": str(input_manifest),
        "evaluator_identity": identity,
        "started_at": utc_now(),
    }
    atomic_write_json(attempt_dir / "attempt.json", attempt)
    environment = os.environ.copy()
    environment["NVIDIA_TF32_OVERRIDE"] = str(
        settings["nvidia_tf32_override"]
    )
    environment["CUBLAS_WORKSPACE_CONFIG"] = str(
        settings["cublas_workspace_config"]
    )
    environment["PYTHONHASHSEED"] = str(settings["python_hash_seed"])
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(provenance.root), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    environment.setdefault("PYTHONUNBUFFERED", "1")
    if settings["offline"]:
        environment.setdefault("HF_HUB_OFFLINE", "1")
        environment.setdefault("TRANSFORMERS_OFFLINE", "1")
        environment.setdefault("DIFFUSERS_OFFLINE", "1")
    started = time.monotonic()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = command_runner(
                command,
                cwd=provenance.root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
    except OSError as exc:
        attempt.update(
            {
                "status": "failed",
                "error": f"could not start evaluator: {exc}",
                "log": str(log_path),
                "finished_at": utc_now(),
            }
        )
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise EvaluationError(
            f"{run.run_id}: could not start official VBench-Long evaluator: {exc}"
        ) from exc
    attempt.update(
        {
            "returncode": int(process.returncode),
            "elapsed_seconds": time.monotonic() - started,
            "log": str(log_path),
            "finished_at": utc_now(),
        }
    )
    if process.returncode != 0:
        attempt["status"] = "failed"
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise EvaluationError(
            f"{run.run_id}: official VBench-Long evaluator failed with "
            f"exit code {process.returncode}; log: {log_path}"
        )
    try:
        post_eval_staged_sha256 = verify_staged_videos(input_dir, inventory)
    except EvaluationError as exc:
        attempt["status"] = "failed"
        attempt["error"] = str(exc)
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise
    if post_eval_staged_sha256 != staged_input_sha256:
        attempt["status"] = "failed"
        attempt["error"] = "staged VBench input inventory changed during evaluation"
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise EvaluationError(f"{run.run_id}: {attempt['error']}")
    result_files = sorted(attempt_dir.glob("*_eval_results.json"))
    if len(result_files) != 1:
        attempt["status"] = "failed"
        attempt["error"] = f"expected exactly one *_eval_results.json, found {result_files}"
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise ResultError(f"{run.run_id}: {attempt['error']}")
    try:
        # Fail on malformed metric payloads before consulting the companion
        # full-info file; the strict pass below then binds every detail to it.
        parse_official_result(result_files[0])
        full_info_files = sorted(attempt_dir.glob("*_full_info.json"))
        if len(full_info_files) != 1:
            raise ResultError(
                f"{run.run_id}: expected exactly one *_full_info.json, found {full_info_files}"
            )
        coverage = validate_official_full_info(
            full_info_files[0], expected_stems, input_dir
        )
        clip_bindings = load_official_clip_bindings(full_info_files[0])
        metrics, aggregate_validation = validate_official_result_evidence(
            result_files[0], expected_stems, clip_bindings
        )
    except ResultError as exc:
        attempt["status"] = "failed"
        attempt["error"] = str(exc)
        atomic_write_json(attempt_dir / "attempt.json", attempt)
        raise
    attempt.update(
        {
            "status": "complete",
            "official_result": str(result_files[0]),
            "official_full_info": str(full_info_files[0]),
            "coverage": coverage,
            "aggregate_validation": aggregate_validation,
        }
    )
    atomic_write_json(attempt_dir / "attempt.json", attempt)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "status": "complete",
        "resumed": False,
        "recovered": False,
        "fingerprint": fingerprint,
        "metadata": dict(run.metadata),
        "video_count": len(inventory),
        "input_manifest": str(input_manifest),
        "staged_input_sha256": staged_input_sha256,
        "official_result": str(result_files[0]),
        "official_full_info": str(full_info_files[0]),
        "coverage": coverage,
        "aggregate_validation": aggregate_validation,
        "raw_attempt_dir": str(attempt_dir),
        "log": str(log_path),
        "metrics": metrics,
        "evaluator_identity": identity,
        "elapsed_seconds": attempt["elapsed_seconds"],
        "completed_at": utc_now(),
    }
    atomic_write_json(run_dir / "run_summary.json", summary)
    return summary


def _average_tie_ranks(values: Sequence[tuple[int, float]]) -> dict[int, float]:
    ordered = sorted(values, key=lambda item: (-item[1], item[0]))
    result: dict[int, float] = {}
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and math.isclose(
            ordered[end][1],
            ordered[cursor][1],
            rel_tol=0.0,
            abs_tol=RANK_TIE_ABS_TOLERANCE,
        ):
            end += 1
        rank = ((cursor + 1) + end) / 2.0
        for index in range(cursor, end):
            result[ordered[index][0]] = rank
        cursor = end
    return result


def infer_rank_group(metadata: Mapping[str, Any]) -> str | None:
    if "rank_group" in metadata:
        value = metadata["rank_group"]
        return None if value is None else str(value)
    if metadata.get("backbone") is not None and metadata.get("duration_seconds") is not None:
        return f"{metadata['duration_seconds']}s::{metadata['backbone']}"
    return None


def aggregate_rows(
    runs: Sequence[RunSpec], summaries: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_by_id = {run.run_id: run for run in runs}
    for run in runs:
        summary = summaries.get(run.run_id)
        row: dict[str, Any] = {
            "run_id": run.run_id,
            "status": "missing" if summary is None else summary.get("status", "unknown"),
            "video_count": 0 if summary is None else summary.get("video_count", 0),
            "metadata": dict(run.metadata),
            "rank_group": infer_rank_group(run.metadata),
            "avg_rank": None,
            "metric_ranks": {},
        }
        if summary is not None and summary.get("error") is not None:
            row["error"] = str(summary["error"])
        if summary is not None and summary.get("status") == "complete":
            row["metrics"] = {
                metric: dict(summary["metrics"][metric])
                for metric in VBENCH_LONG_METRICS
            }
            row["coverage"] = dict(summary.get("coverage", {}))
            row["aggregate_validation"] = dict(
                summary.get("aggregate_validation", {})
            )
            row["official_result"] = summary.get("official_result")
            row["official_full_info"] = summary.get("official_full_info")
            row["evaluator_fingerprint"] = summary.get("fingerprint")
            identity = summary.get("evaluator_identity", {})
            if isinstance(identity, Mapping):
                row["required_assets_sha256"] = identity.get(
                    "required_assets_sha256"
                )
                row["runtime_identity_sha256"] = identity.get(
                    "runtime_identity_sha256"
                )
        rows.append(row)
    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row["status"] == "complete" and row["rank_group"] is not None:
            grouped.setdefault(str(row["rank_group"]), []).append(index)
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        for metric in VBENCH_LONG_METRICS:
            ranks = _average_tie_ranks(
                [(index, float(rows[index]["metrics"][metric]["raw"])) for index in indices]
            )
            for index, rank in ranks.items():
                rows[index]["metric_ranks"][metric] = rank
        for index in indices:
            metric_ranks = rows[index]["metric_ranks"]
            if len(metric_ranks) == len(VBENCH_LONG_METRICS):
                rows[index]["avg_rank"] = sum(metric_ranks.values()) / len(VBENCH_LONG_METRICS)
    if set(run_by_id) != {row["run_id"] for row in rows}:
        raise AssertionError("aggregate row inventory changed unexpectedly")
    return rows


def write_aggregate_outputs(
    output_root: Path,
    suite: SuiteSpec,
    rows: Sequence[Mapping[str, Any]],
    provenance: VBenchProvenance,
    settings: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
) -> tuple[Path, Path]:
    table_json = output_root / "vbench_long_table.json"
    table_csv = output_root / "vbench_long_table.csv"
    identity = evaluator_identity(provenance, runtime_identity)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "suite_source": str(suite.source),
        "score_scale": "percent (official normalized score multiplied by 100)",
        "rank_rule": "descending per metric; average ties; Avg. Rank uses unrounded values",
        "metrics": list(VBENCH_LONG_METRICS),
        "vbench": {
            "root": str(provenance.root),
            "revision": provenance.revision,
            "remote": provenance.remote,
            "dirty": provenance.dirty,
            "source_sha256": dict(provenance.source_sha256),
            "required_assets": list(provenance.required_assets),
            "required_assets_sha256": identity["required_assets_sha256"],
            "runtime_identity": identity["runtime_identity"],
            "runtime_identity_sha256": identity["runtime_identity_sha256"],
            "settings": dict(settings),
        },
        "rows": list(rows),
    }
    atomic_write_json(table_json, payload)
    with table_csv.open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "run_id",
            "status",
            *STANDARD_METADATA_COLUMNS,
            "video_count",
            *VBENCH_LONG_METRICS,
            "avg_rank",
            "error",
            "official_result",
            "evaluator_fingerprint",
            "required_assets_sha256",
            "runtime_identity_sha256",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            metadata = row.get("metadata", {})
            csv_row: dict[str, Any] = {
                "run_id": row["run_id"],
                "status": row["status"],
                "video_count": row.get("video_count", ""),
                "error": row.get("error", ""),
                "official_result": row.get("official_result", ""),
                "evaluator_fingerprint": row.get("evaluator_fingerprint", ""),
                "required_assets_sha256": row.get("required_assets_sha256", ""),
                "runtime_identity_sha256": row.get("runtime_identity_sha256", ""),
            }
            for key in STANDARD_METADATA_COLUMNS:
                value = row.get("rank_group") if key == "rank_group" else metadata.get(key)
                csv_row[key] = "" if value is None else value
            metrics = row.get("metrics", {})
            for metric in VBENCH_LONG_METRICS:
                value = metrics.get(metric, {}).get("percent")
                csv_row[metric] = "" if value is None else f"{float(value):.6f}"
            avg_rank = row.get("avg_rank")
            csv_row["avg_rank"] = "" if avg_rank is None else f"{float(avg_rank):.6f}"
            writer.writerow(csv_row)
    return table_json, table_csv


def evaluate_suite(
    suite: SuiteSpec,
    *,
    output_root: Path,
    python: str,
    provenance: VBenchProvenance,
    settings: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
    hash_inputs: bool = True,
    resume: bool = True,
    fail_fast: bool = False,
    command_runner: CommandRunner = subprocess.run,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "suite_state.json"
    identity = evaluator_identity(provenance, runtime_identity)
    state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "suite_source": str(suite.source),
        "started_at": utc_now(),
        "evaluator_identity": identity,
        "runs": {run.run_id: {"status": "queued"} for run in suite.runs},
    }
    atomic_write_json(state_path, state)
    summaries: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    for run in suite.runs:
        state["runs"][run.run_id] = {"status": "running", "started_at": utc_now()}
        atomic_write_json(state_path, state)
        try:
            summary = execute_run(
                run,
                output_root=output_root,
                python=python,
                provenance=provenance,
                settings=settings,
                runtime_identity=runtime_identity,
                hash_inputs=hash_inputs,
                resume=resume,
                command_runner=command_runner,
            )
        except EvaluationError as exc:
            failure = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run.run_id,
                "status": "failed",
                "metadata": dict(run.metadata),
                "video_count": len(run.videos),
                "error": str(exc),
                "failed_at": utc_now(),
                "evaluator_identity": identity,
            }
            failures.append(failure)
            summaries[run.run_id] = failure
            atomic_write_json(
                output_root / "runs" / run.run_id / "run_summary.json", failure
            )
            state["runs"][run.run_id] = failure
            atomic_write_json(state_path, state)
            if fail_fast:
                break
        else:
            summaries[run.run_id] = summary
            state["runs"][run.run_id] = {
                "status": "complete",
                "resumed": bool(summary.get("resumed", False)),
                "fingerprint": summary["fingerprint"],
                "summary": str(output_root / "runs" / run.run_id / "run_summary.json"),
            }
            atomic_write_json(state_path, state)
    rows = aggregate_rows(suite.runs, summaries)
    table_json, table_csv = write_aggregate_outputs(
        output_root, suite, rows, provenance, settings, runtime_identity
    )
    state.update(
        {
            "status": "failed" if failures else "complete",
            "completed_at": utc_now(),
            "failures": failures,
            "table_json": str(table_json),
            "table_csv": str(table_csv),
        }
    )
    atomic_write_json(state_path, state)
    return rows, failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run official VBench-Long on every run in an experiment suite"
    )
    parser.add_argument(
        "source",
        type=Path,
        help="evaluation manifest, suite_status.json, matrix_manifest.json, or video directory",
    )
    parser.add_argument("--vbench-root", type=Path, required=True)
    parser.add_argument(
        "--vbench-config",
        type=Path,
        help=(
            "optional machine-specific VBench settings/assets JSON; overrides the "
            "source manifest's vbench object and resolves relative assets from this file"
        ),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--expected-vbench-revision",
        default=None,
        help=f"default: manifest revision or reviewed {REVIEWED_VBENCH_REVISION}",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hash-inputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-dirty-vbench", action="store_true")
    parser.add_argument("--allow-unverified-vbench", action="store_true")
    parser.add_argument("--allow-unlisted-model-assets", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        suite = load_suite(args.source)
        output_root = (
            args.output_root.resolve()
            if args.output_root is not None
            else suite.output_root
        )
        if output_root is None and not args.check_only:
            raise ManifestError(
                "set --output-root or evaluation_output_root in the manifest"
            )
        asset_base = suite.source.parent if suite.source.is_file() else suite.source
        if args.vbench_config is not None:
            vbench, asset_base = load_vbench_config(args.vbench_config)
            suite = SuiteSpec(
                source=suite.source,
                runs=suite.runs,
                output_root=suite.output_root,
                vbench=vbench,
            )
        expected_revision = (
            args.expected_vbench_revision
            or suite.vbench.get("revision")
            or REVIEWED_VBENCH_REVISION
        )
        provenance = inspect_vbench_source(
            args.vbench_root,
            expected_revision=str(expected_revision),
            required_assets=suite.vbench.get("required_assets"),
            asset_base=asset_base,
            allow_unverified=args.allow_unverified_vbench,
            allow_dirty=args.allow_dirty_vbench,
            allow_unlisted_model_assets=args.allow_unlisted_model_assets,
        )
        runtime_identity = preflight_python_environment(
            args.python, provenance.root, require_cuda=not args.check_only
        )
        settings = evaluator_settings(suite.vbench)
        if args.check_only:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "suite": str(suite.source),
                        "run_count": len(suite.runs),
                        "video_count": sum(len(run.videos) for run in suite.runs),
                        "metrics": list(VBENCH_LONG_METRICS),
                        "vbench_revision": provenance.revision,
                        "required_assets_sha256": evaluator_identity(
                            provenance, runtime_identity
                        )["required_assets_sha256"],
                        "runtime_identity": runtime_identity,
                    },
                    indent=2,
                )
            )
            return 0
        assert output_root is not None
        _, failures = evaluate_suite(
            suite,
            output_root=output_root,
            python=args.python,
            provenance=provenance,
            settings=settings,
            runtime_identity=runtime_identity,
            hash_inputs=args.hash_inputs,
            resume=args.resume,
            fail_fast=args.fail_fast,
        )
        if failures:
            print(
                f"VBench-Long suite finished with {len(failures)} failed run(s); "
                f"see {output_root / 'suite_state.json'}",
                file=sys.stderr,
            )
            return 1
        print(output_root / "vbench_long_table.json")
        print(output_root / "vbench_long_table.csv")
        return 0
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
