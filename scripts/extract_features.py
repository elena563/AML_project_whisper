# use: python scripts/extract_features.py --model tiny.en

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[1]
WHISPER_FORK = (
    REPO_ROOT
    / "third_party"
    / "whisper_at"
    / "src"
    / "noise_robust_asr"
    / "intermediate_feat_extract"
    / "whisper_feat_extracrt"
)
UPSTREAM_SRC = REPO_ROOT / "third_party" / "whisper_at" / "src"

sys.path.insert(0, str(UPSTREAM_SRC))
sys.path.insert(0, str(WHISPER_FORK))

import whisper
from skimage.measure import block_reduce


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract all Whisper encoder layers for ESC-50 WAV clips."
    )
    parser.add_argument(
        "--model",
        choices=("tiny.en", "base.en", "small.en", "large-v1"),
        default="tiny.en",
        help="Whisper model to load (default: tiny.en)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for feature extraction (default: cpu)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local compatible Whisper .pt checkpoint; overrides --model",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help="WAV directory; auto-detects the common ESC-50 data layouts by default",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: features/esc50/<model>)",
    )
    parser.add_argument(
        "--target-steps",
        type=int,
        default=25,
        help="Temporal steps after pooling (default: 25)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N sorted clips (useful for a small test)",
    )
    return parser.parse_args()


def resolve_audio_dir(requested: Path | None) -> Path:
    if requested is not None:
        audio_dir = requested if requested.is_absolute() else REPO_ROOT / requested
        audio_dir = audio_dir.resolve()
        if not audio_dir.is_dir():
            raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
        return audio_dir

    candidates = (
        REPO_ROOT / "data" / "ESC-50" / "audio",
        REPO_ROOT / "data" / "ESC-50-master" / "audio",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    expected = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "ESC-50 audio directory not found. Extract the official ESC-50 "
        f"audio/ folder into one of:\n{expected}"
    )


def list_audio_files(audio_dir: Path, limit: int | None) -> list[Path]:
    paths = sorted(
        audio_dir.rglob("*.wav"),
        key=lambda path: path.relative_to(audio_dir).as_posix().casefold(),
    )
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No WAV clips found under {audio_dir}")
    return paths


def load_audio_16khz(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != whisper.audio.SAMPLE_RATE:
        divisor = math.gcd(sample_rate, whisper.audio.SAMPLE_RATE)
        audio = resample_poly(
            audio,
            whisper.audio.SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def extract_one(
    model: whisper.Whisper, audio: np.ndarray, target_steps: int
) -> tuple[np.ndarray, int, int]:
    with torch.inference_mode():
        mel, all_layers = model.transcribe_audio(audio, fp16=False)

    layer_first = all_layers[0].permute(2, 0, 1).detach().cpu().numpy()
    layer_first = layer_first[1:]
    encoder_steps = layer_first.shape[1]
    if encoder_steps % target_steps:
        raise ValueError(
            f"Encoder produced {encoder_steps} steps, which cannot be pooled "
            f"exactly to {target_steps} steps"
        )

    pool_factor = encoder_steps // target_steps
    pooled = block_reduce(layer_first, (1, pool_factor, 1), np.mean)
    if pooled.shape[1] != target_steps:
        raise RuntimeError(
            f"Pooling produced {pooled.shape[1]} steps; expected {target_steps}"
        )
    return (
        np.ascontiguousarray(pooled, dtype=np.float16),
        pool_factor,
        mel.shape[-1],
    )


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device(device_name)


def input_signature(audio_dir: Path, paths: list[Path]) -> list[dict[str, Any]]:
    signature = []
    for path in paths:
        stat = path.stat()
        signature.append(
            {
                "audio": path.relative_to(audio_dir).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return signature


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    os.replace(temporary, path)


def write_manifest(path: Path, paths: list[Path], audio_dir: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "audio", "feature_index"))
        for index, audio_path in enumerate(paths):
            writer.writerow(
                (
                    index,
                    audio_path.relative_to(audio_dir).as_posix(),
                    index,
                )
            )
    os.replace(temporary, path)


def open_memmaps(
    output_dir: Path,
    run_config: dict[str, Any],
    paths: list[Path],
    audio_dir: Path,
    model: whisper.Whisper,
    target_steps: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    run_path = output_dir / "run.json"
    features_path = output_dir / "features.npy"
    progress_path = output_dir / "progress.npy"

    if run_path.exists():
        with run_path.open("r", encoding="utf-8") as stream:
            run_info = json.load(stream)
        existing_config = run_info.get("config")
        if not isinstance(existing_config, dict):
            raise RuntimeError(f"Existing run at {output_dir} has invalid config")
        existing_device = run_info.get(
            "device", existing_config.get("device", "cpu")
        )
        requested_device = run_config["device"]
        if existing_device != requested_device:
            raise RuntimeError(
                f"Cannot resume {output_dir}: run device is "
                f"{existing_device!r}, requested device is {requested_device!r}"
            )
        normalized_config = dict(existing_config)
        normalized_config.setdefault("device", "cpu")
        if normalized_config != run_config:
            raise RuntimeError(
                f"Existing run at {output_dir} has a different model, input "
                "file set, or target shape. Choose another --output-dir to "
                "preserve the existing run."
            )
        if not features_path.is_file() or not progress_path.is_file():
            raise RuntimeError(
                f"Incomplete run metadata in {output_dir}; expected both "
                "features.npy and progress.npy"
            )
        features = np.load(features_path, mmap_mode="r+")
        progress = np.load(progress_path, mmap_mode="r+")
        expected_shape = tuple(run_info["shape"])
        if (
            features.shape != expected_shape
            or features.dtype != np.float16
            or progress.shape != (len(paths),)
            or progress.dtype != np.uint8
        ):
            raise RuntimeError(
                f"Existing memmaps at {output_dir} do not match run metadata"
            )
        if "device" not in run_info or "device" not in existing_config:
            run_info["device"] = requested_device
            run_info["config"] = normalized_config
            atomic_write_json(run_path, run_info)
        return features, progress, run_info

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Output directory {output_dir} is non-empty but has no run.json; "
            "choose another --output-dir or inspect it before resuming."
        )

    first_audio = load_audio_16khz(paths[0])
    first_feature, pool_factor, mel_frames = extract_one(
        model, first_audio, target_steps
    )
    expected_feature_shape = (
        model.dims.n_audio_layer,
        target_steps,
        model.dims.n_audio_state,
    )
    if first_feature.shape != expected_feature_shape:
        raise RuntimeError(
            f"Extracted feature shape {first_feature.shape}; expected "
            f"{expected_feature_shape}"
        )

    run_info = {
        "config": run_config,
        "device": run_config["device"],
        "whisper_version": whisper.__version__,
        "whisper_file": whisper.__file__,
        "shape": [len(paths), *expected_feature_shape],
        "dtype": "float16",
        "pool_factor": pool_factor,
        "encoder_steps": target_steps * pool_factor,
        "mel_frames": mel_frames,
        "feature_method": "transcribe_audio/all_nopool/drop-first/block_reduce",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_path, run_info)
    write_manifest(output_dir / "manifest.csv", paths, audio_dir)
    features = np.lib.format.open_memmap(
        features_path,
        mode="w+",
        dtype=np.float16,
        shape=tuple(run_info["shape"]),
    )
    progress = np.lib.format.open_memmap(
        progress_path,
        mode="w+",
        dtype=np.uint8,
        shape=(len(paths),),
    )
    progress[:] = 0
    features[0] = first_feature
    features.flush()
    progress[0] = 1
    progress.flush()
    logging.info(
        "Initialized %s: shape=%s, dtype=float16, pool_factor=%d",
        output_dir,
        tuple(features.shape),
        pool_factor,
    )
    return features, progress, run_info


def load_model(
    model_name: str,
    checkpoint: Path | None,
    device: torch.device,
) -> whisper.Whisper:
    source = str(checkpoint) if checkpoint is not None else model_name
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    logging.info("Loading Whisper %s on %s", source, device)
    try:
        model = whisper.load_model(source, device=device)
    except (OSError, RuntimeError):
        if checkpoint is None:
            logging.error(
                "Failed to load Whisper %s on %s. Check model availability, "
                "network access, GPU memory, or use --checkpoint with a "
                "compatible local .pt file.",
                source,
                device,
            )
        raise
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    if args.target_steps < 1:
        raise ValueError("--target-steps must be positive")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    device = resolve_device(args.device)
    logging.info(
        "Whisper version=%s file=%s", whisper.__version__, whisper.__file__
    )
    if device.type == "cpu":
        torch.set_num_threads(6)
    audio_dir = resolve_audio_dir(args.audio_dir)
    paths = list_audio_files(audio_dir, args.limit)
    source_signature = input_signature(audio_dir, paths)

    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    model_name = args.model
    checkpoint_signature = None
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        stat = checkpoint.stat()
        checkpoint_signature = {
            "path": str(checkpoint),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    model_key = str(checkpoint) if checkpoint is not None else model_name
    config = {
        "model": model_key,
        "checkpoint": checkpoint_signature,
        "whisper_version": whisper.__version__,
        "audio_dir": str(audio_dir),
        "inputs": source_signature,
        "target_steps": args.target_steps,
        "device": device.type,
    }

    if args.output_dir is None:
        output_dir = REPO_ROOT / "features" / "esc50" / (
            checkpoint.stem if checkpoint is not None else model_name
        )
    else:
        output_dir = args.output_dir
        if not output_dir.is_absolute():
            output_dir = REPO_ROOT / output_dir
    output_dir = output_dir.resolve()

    model = load_model(model_name, checkpoint, device)
    logging.info(
        "Model layers=%d, representation dimension=%d; clips=%d; target steps=%d",
        model.dims.n_audio_layer,
        model.dims.n_audio_state,
        len(paths),
        args.target_steps,
    )
    features, progress, run_info = open_memmaps(
        output_dir,
        config,
        paths,
        audio_dir,
        model,
        args.target_steps,
    )
    pool_factor = run_info["pool_factor"]
    logging.info(
        "Feature tensor shape=%s, dtype=%s; temporal pooling factor=%d",
        tuple(features.shape),
        features.dtype,
        pool_factor,
    )

    completed_before = int(np.count_nonzero(progress))
    logging.info(
        "Resuming at %d/%d completed clips", completed_before, len(paths)
    )
    for index, audio_path in enumerate(paths):
        if progress[index]:
            continue
        audio = load_audio_16khz(audio_path)
        feature, current_pool_factor, mel_frames = extract_one(
            model, audio, args.target_steps
        )
        if current_pool_factor != pool_factor or mel_frames != run_info["mel_frames"]:
            raise RuntimeError(
                f"Feature geometry changed for {audio_path}; expected "
                f"pool_factor={pool_factor}, mel_frames={run_info['mel_frames']}, "
                f"got pool_factor={current_pool_factor}, mel_frames={mel_frames}"
            )
        if feature.shape != features.shape[1:]:
            raise RuntimeError(
                f"Feature shape changed for {audio_path}: {feature.shape}"
            )
        features[index] = feature
        features.flush()
        progress[index] = 1
        progress.flush()
        logging.info(
            "[%d/%d] extracted %s (%s)",
            index + 1,
            len(paths),
            audio_path.relative_to(audio_dir).as_posix(),
            tuple(feature.shape),
        )

    logging.info(
        "Complete: %s; tensor=%s; fp16; use np.load(..., mmap_mode='r')",
        output_dir / "features.npy",
        tuple(features.shape),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
