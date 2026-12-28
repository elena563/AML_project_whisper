from __future__ import annotations

import argparse
import importlib
import math
import sys
import urllib.error
from pathlib import Path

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

TLTR = importlib.import_module("whisper_at_train.models").TLTR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke test the vendored Whisper feature path and Whisper-AT TLTR."
    )
    parser.add_argument("--model", default="tiny.en", help="Whisper model name")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local compatible Whisper .pt checkpoint; overrides --model",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "ESC-50-master" / "audio",
        help="Directory containing ESC-50 WAV clips",
    )
    parser.add_argument("--num-clips", type=int, default=5)
    parser.add_argument("--synthetic-seconds", type=int, default=5)
    parser.add_argument("--pool-factor", type=int, default=20)
    parser.add_argument("--label-dim", type=int, default=50)
    parser.add_argument("--reduced-dim", type=int, default=512)
    parser.add_argument("--time-heads", type=int, default=1)
    parser.add_argument("--layer-heads", type=int, default=8)
    return parser.parse_args()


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


def extract_features(
    model: whisper.Whisper, audio: np.ndarray, pool_factor: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mel, all_layers = model.transcribe_audio(audio, fp16=False)
    layer_first = all_layers[0].permute(2, 0, 1).detach().cpu().numpy()
    layer_first = layer_first[1:]
    pooled = block_reduce(layer_first, (1, pool_factor, 1), np.mean)
    features = torch.from_numpy(np.ascontiguousarray(pooled)).float()
    return mel, features


def main() -> int:
    args = parse_args()
    if min(args.num_clips, args.synthetic_seconds, args.pool_factor) < 1:
        raise ValueError(
            "--num-clips, --synthetic-seconds, and --pool-factor must be positive"
        )
    if min(args.label_dim, args.reduced_dim, args.time_heads, args.layer_heads) < 1:
        raise ValueError("TLTR dimensions and attention-head counts must be positive")
    if args.reduced_dim % args.time_heads or args.reduced_dim % args.layer_heads:
        raise ValueError(
            "--reduced-dim must be divisible by both --time-heads and --layer-heads"
        )

    torch.set_num_threads(6)
    device = torch.device("cpu")
    checkpoint = str(args.checkpoint) if args.checkpoint else args.model
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    print(f"Whisper version: {whisper.__version__}")
    print(f"Whisper file: {whisper.__file__}")
    print(f"Loading {checkpoint!r} on {device}...")
    try:
        model = whisper.load_model(checkpoint, device=device)
    except (OSError, RuntimeError, urllib.error.URLError) as exc:
        if args.checkpoint is None:
            print(
                "Whisper's model URL/download failed. This fork uses the URLs "
                "and SHA-256 checks in its whisper/__init__.py; a retired URL, "
                "network/proxy error, or incomplete download can cause this."
            )
            print(
                "Download a compatible tiny .pt checkpoint and rerun with "
                '--checkpoint "C:\\path\\to\\tiny.pt".'
            )
        print(f"Load error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    model.eval()
    print(
        f"Model loaded: n_audio_layer={model.dims.n_audio_layer}, "
        f"rep_dim={model.dims.n_audio_state}"
    )

    clip_paths = sorted(args.data_dir.rglob("*.wav"))[: args.num_clips]
    if not clip_paths:
        print(
            f"No ESC-50 WAV clips found at {args.data_dir}.\n"
            "Download the official ESC-50 ZIP from "
            "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip "
            "and extract its audio/ directory to data/ESC-50-master/audio/ "
            "(so that data/ESC-50-master/audio/*.wav exists)."
        )
    else:
        print(f"Processing {len(clip_paths)} clip(s) from {args.data_dir}")

    first_features: torch.Tensor | None = None
    for clip_path in clip_paths:
        audio = load_audio_16khz(clip_path)
        mel, features = extract_features(model, audio, args.pool_factor)
        duration = len(audio) / whisper.audio.SAMPLE_RATE
        padded_or_trimmed = (
            mel.shape[-1] * whisper.audio.HOP_LENGTH / whisper.audio.SAMPLE_RATE
        )
        print(
            f"{clip_path.name}: shape={tuple(features.shape)} "
            f"(layers={features.shape[0]}, time_steps={features.shape[1]}, "
            f"rep_dim={features.shape[2]}), source_seconds={duration:.2f}, "
            f"mel_seconds={padded_or_trimmed:.2f}, "
            f"padded_to_10s={duration < padded_or_trimmed}"
        )
        if first_features is None:
            first_features = features

    if first_features is None:
        print(
            "Checking the upstream 10-second path with a synthetic "
            f"{args.synthetic_seconds}-second clip."
        )
        synthetic_audio = np.zeros(
            whisper.audio.SAMPLE_RATE * args.synthetic_seconds, dtype=np.float32
        )
        mel, first_features = extract_features(
            model, synthetic_audio, args.pool_factor
        )
        print(
            f"synthetic 5s clip: shape={tuple(first_features.shape)}, "
            f"mel_frames={mel.shape[-1]}, "
            f"pooled_steps={first_features.shape[1]}"
        )

    n_layer, time_steps, rep_dim = first_features.shape
    if rep_dim != model.dims.n_audio_state:
        raise RuntimeError(
            f"Feature width {rep_dim} does not match model width "
            f"{model.dims.n_audio_state}"
        )
    if n_layer != model.dims.n_audio_layer:
        raise RuntimeError(
            f"Extracted {n_layer} layers, model declares "
            f"{model.dims.n_audio_layer}"
        )

    mode = (
        f"lw_down_tr_{args.reduced_dim}_{args.time_heads}_{args.layer_heads}"
    )
    tltr = TLTR(
        label_dim=args.label_dim,
        n_layer=n_layer,
        rep_dim=rep_dim,
        mode=mode,
    ).to(device)
    tltr.eval()
    fake_input = torch.randn(2, n_layer, time_steps, rep_dim, device=device)
    with torch.inference_mode():
        output = tltr(fake_input)
    print(
        f"TLTR mode={mode}, input={tuple(fake_input.shape)}, "
        f"output={tuple(output.shape)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
