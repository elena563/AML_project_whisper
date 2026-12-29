from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly
from transformers import AutoModel, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000
MODEL_IDS = {
    "wav2vec-base": "facebook/wav2vec2-base-960h",
    "wav2vec-robust-large": "facebook/wav2vec2-large-robust-ft-swbd-300h",
    "hubert-large": "facebook/hubert-large-ls960-ft",
    "hubert-xlarge": "facebook/hubert-xlarge-ls960-ft",
}
MODEL_SPECS = {
    "wav2vec-base": (12, 768),
    "wav2vec-robust-large": (24, 1024),
    "hubert-large": (24, 1024),
    "hubert-xlarge": (48, 1280),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract time-averaged SSL encoder layers for ESC-50 WAV clips."
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_SPECS),
        default="wav2vec-base",
        help="Model alias (default: wav2vec-base)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for feature extraction (default: cpu)",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help="WAV directory; auto-detects common ESC-50 data layouts by default",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: features/esc50_ssl/<model slug>)",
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
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError(f"Audio clip is empty: {path}")
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(
            audio,
            SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def extract_one(
    model: torch.nn.Module,
    processor: Any,
    audio: np.ndarray,
    n_layer: int,
    feature_dim: int,
    device: torch.device,
) -> np.ndarray:
    encoded = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    inputs = {
        key: value.to(device=device)
        for key, value in encoded.items()
        if isinstance(value, torch.Tensor)
    }
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states
    expected_states = n_layer + 1
    if hidden_states is None or len(hidden_states) != expected_states:
        actual = None if hidden_states is None else len(hidden_states)
        raise RuntimeError(
            f"Model returned {actual} hidden states; expected "
            f"{expected_states} (embedding plus {n_layer} encoder layers)"
        )

    layer_features = []
    for layer_index, hidden_state in enumerate(hidden_states[1:], start=1):
        if (
            hidden_state.ndim != 3
            or hidden_state.shape[0] != 1
            or hidden_state.shape[2] != feature_dim
        ):
            raise RuntimeError(
                f"Hidden state {layer_index} has shape "
                f"{tuple(hidden_state.shape)}; expected [1, time, {feature_dim}]"
            )
        layer_features.append(hidden_state.mean(dim=1).squeeze(0))

    feature = torch.stack(layer_features).to(dtype=torch.float16).cpu().numpy()
    expected_shape = (n_layer, feature_dim)
    if feature.shape != expected_shape:
        raise RuntimeError(
            f"Extracted feature shape {feature.shape}; expected {expected_shape}"
        )
    return np.ascontiguousarray(feature, dtype=np.float16)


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
    run_info: dict[str, Any],
    paths: list[Path],
    audio_dir: Path,
    model: torch.nn.Module,
    processor: Any,
    n_layer: int,
    feature_dim: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    run_path = output_dir / "run.json"
    features_path = output_dir / "features.npy"
    progress_path = output_dir / "progress.npy"
    manifest_path = output_dir / "manifest.csv"

    if run_path.exists():
        with run_path.open("r", encoding="utf-8") as stream:
            existing_run = json.load(stream)
        existing_config = existing_run.get("config")
        if not isinstance(existing_config, dict):
            raise RuntimeError(f"Existing run at {output_dir} has invalid config")
        existing_device = existing_run.get(
            "device", existing_config.get("device", "cpu")
        )
        requested_device = run_info["device"]
        if existing_device != requested_device:
            raise RuntimeError(
                f"Cannot resume {output_dir}: run device is "
                f"{existing_device!r}, requested device is {requested_device!r}"
            )
        normalized_config = dict(existing_config)
        normalized_config.setdefault("device", "cpu")
        if normalized_config != run_info["config"]:
            raise RuntimeError(
                f"Existing run at {output_dir} has a different model, input "
                "file set, or feature configuration. Choose another --output-dir "
                "to preserve the existing run."
            )
        if not all(
            path.is_file()
            for path in (features_path, progress_path, manifest_path)
        ):
            raise RuntimeError(
                f"Incomplete run metadata in {output_dir}; expected "
                "features.npy, progress.npy, and manifest.csv"
            )
        if any(
            existing_run.get(key) != run_info[key]
            for key in (
                "model_id",
                "transformers_version",
                "torch_version",
                "input_signature",
                "n_layer",
                "feature_dim",
                "shape",
                "dtype",
                "feature_method",
            )
        ):
            raise RuntimeError(
                f"Existing run metadata in {output_dir} does not match its config"
            )

        features = np.load(features_path, mmap_mode="r+")
        progress = np.load(progress_path, mmap_mode="r+")
        if (
            features.shape != tuple(run_info["shape"])
            or features.dtype != np.float16
            or progress.shape != (len(paths),)
            or progress.dtype != np.uint8
            or np.any(progress > 1)
        ):
            raise RuntimeError(
                f"Existing memmaps at {output_dir} do not match run metadata"
            )
        if "device" not in existing_run or "device" not in existing_config:
            existing_run["device"] = requested_device
            existing_run["config"] = normalized_config
            atomic_write_json(run_path, existing_run)
        return features, progress

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Output directory {output_dir} is non-empty but has no run.json; "
            "choose another --output-dir or inspect it before resuming."
        )

    first_audio = load_audio_16khz(paths[0])
    first_feature = extract_one(
        model, processor, first_audio, n_layer, feature_dim, device
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest_path, paths, audio_dir)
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
    atomic_write_json(run_path, run_info)
    logging.info(
        "Initialized %s: shape=%s, dtype=float16",
        output_dir,
        tuple(features.shape),
    )
    return features, progress


def load_model(
    model_alias: str,
    device: torch.device,
) -> tuple[Any, torch.nn.Module, int, int]:
    model_id = MODEL_IDS[model_alias]
    expected_layers, expected_dim = MODEL_SPECS[model_alias]
    logging.info("Loading %s on %s", model_id, device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.to(device)
    model.eval()

    n_layer = getattr(model.config, "num_hidden_layers", None)
    feature_dim = getattr(model.config, "hidden_size", None)
    if n_layer != expected_layers or feature_dim != expected_dim:
        raise RuntimeError(
            f"Model config for {model_id} has {n_layer} layers and dimension "
            f"{feature_dim}; expected {expected_layers} layers and dimension "
            f"{expected_dim}"
        )
    return processor, model, n_layer, feature_dim


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    audio_dir = resolve_audio_dir(args.audio_dir)
    paths = list_audio_files(audio_dir, args.limit)
    source_signature = input_signature(audio_dir, paths)
    model_id = MODEL_IDS[args.model]
    feature_method = (
        "hubert_hidden_states/drop-embedding/mean-time"
        if model_id.startswith("facebook/hubert-")
        else "wav2vec2_hidden_states/drop-embedding/mean-time"
    )
    config = {
        "model_id": model_id,
        "transformers_version": transformers.__version__,
        "torch_version": str(torch.__version__),
        "audio_dir": str(audio_dir),
        "input_signature": source_signature,
        "sample_rate": SAMPLE_RATE,
        "feature_method": feature_method,
        "dtype": "float16",
        "device": device.type,
    }

    model_slug = model_id.rsplit("/", 1)[-1]
    if args.output_dir is None:
        output_dir = REPO_ROOT / "features" / "esc50_ssl" / model_slug
    else:
        output_dir = args.output_dir
        if not output_dir.is_absolute():
            output_dir = REPO_ROOT / output_dir
    output_dir = output_dir.resolve()

    processor, model, n_layer, feature_dim = load_model(args.model, device)
    shape = [len(paths), n_layer, feature_dim]
    config["n_layer"] = n_layer
    config["feature_dim"] = feature_dim
    run_info = {
        **config,
        "input_signature": source_signature,
        "shape": shape,
        "config": config,
    }
    logging.info(
        "Model layers=%d, feature dimension=%d; clips=%d",
        n_layer,
        feature_dim,
        len(paths),
    )

    features, progress = open_memmaps(
        output_dir,
        run_info,
        paths,
        audio_dir,
        model,
        processor,
        n_layer,
        feature_dim,
        device,
    )
    completed_before = int(np.count_nonzero(progress))
    logging.info(
        "Resuming at %d/%d completed clips", completed_before, len(paths)
    )
    for index, audio_path in enumerate(paths):
        if progress[index]:
            continue
        audio = load_audio_16khz(audio_path)
        feature = extract_one(
            model, processor, audio, n_layer, feature_dim, device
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
