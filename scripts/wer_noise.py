from __future__ import annotations

import argparse
import csv
import importlib
import importlib.metadata
import json
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import jiwer
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForCTC, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_data import mix_audio, resample_noise


SAMPLE_RATE = 16_000
EXPECTED_CLIPS = 10
EXPECTED_CLASSES = tuple(range(50))
EXPECTED_SNRS = (-10.0, 20.0)
CSV_FIELDS = (
    "model",
    "family",
    "condition",
    "snr_db",
    "noise_class_id",
    "noise_category",
    "num_utterances",
    "num_edits",
    "num_reference_words",
    "wer",
)

WHISPER_MODELS = ("tiny.en", "base.en", "small.en", "large-v1")
CTC_MODEL_IDS = {
    "wav2vec2-base-960h": "facebook/wav2vec2-base-960h",
    "wav2vec2-large-robust-ft-swbd-300h": (
        "facebook/wav2vec2-large-robust-ft-swbd-300h"
    ),
    "hubert-large-ls960-ft": "facebook/hubert-large-ls960-ft",
    "hubert-xlarge-ls960-ft": "facebook/hubert-xlarge-ls960-ft",
}
MODEL_ALIASES = {
    "wav2vec-base": "wav2vec2-base-960h",
    "wav2vec-robust-large": "wav2vec2-large-robust-ft-swbd-300h",
    "hubert-large": "hubert-large-ls960-ft",
    "hubert-xlarge": "hubert-xlarge-ls960-ft",
}
DEFAULT_MODELS = (*WHISPER_MODELS, *CTC_MODEL_IDS)


@dataclass(frozen=True)
class Clip:
    clip_id: str
    audio_path: Path
    transcript: str


@dataclass(frozen=True)
class NoiseMix:
    clip_id: str
    class_id: int
    category: str
    audio_path: Path
    snr_db: float
    seed: int


@dataclass
class Counts:
    num_utterances: int = 0
    num_edits: int = 0
    num_reference_words: int = 0

    @property
    def wer(self) -> float:
        if self.num_reference_words == 0:
            raise ValueError("Cannot calculate WER with no reference words")
        return self.num_edits / self.num_reference_words


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute clean and ESC-50 noise WER from the result manifests."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help=(
            "Canonical model slugs (default: all) or SSL extraction aliases"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for inference (default: cpu)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory containing manifests and receiving WER outputs",
    )
    parser.add_argument(
        "--librispeech-root",
        type=Path,
        help="LibriSpeech test-clean directory (or its parent)",
    )
    parser.add_argument(
        "--esc50-root",
        type=Path,
        help="ESC-50 dataset directory or its audio/ directory",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def resolve_librispeech_root(requested: Path | None) -> Path:
    if requested is not None:
        root = resolve_path(requested)
        if (root / "test-clean").is_dir():
            root = root / "test-clean"
        if root.is_dir():
            return root.resolve()
        raise FileNotFoundError(f"LibriSpeech directory not found: {root}")

    candidates = (
        REPO_ROOT / "data" / "LibriSpeech" / "test-clean",
        REPO_ROOT / "data" / "librispeech" / "test-clean",
        REPO_ROOT / "data" / "LibriSpeech",
        REPO_ROOT / "data" / "librispeech",
    )
    for candidate in candidates:
        if candidate.is_dir():
            if candidate.name.casefold() == "librispeech":
                nested_root = candidate / "test-clean"
                if nested_root.is_dir():
                    return nested_root.resolve()
            return candidate.resolve()
    expected = "\n".join(f"  - {path}" for path in candidates[:2])
    raise FileNotFoundError(
        "LibriSpeech test-clean directory not found. Expected one of:\n"
        f"{expected}"
    )


def resolve_esc50_audio_root(requested: Path | None) -> Path:
    if requested is not None:
        root = resolve_path(requested)
        audio_root = root if root.name.casefold() == "audio" else root / "audio"
        if audio_root.is_dir():
            return audio_root.resolve()
        raise FileNotFoundError(f"ESC-50 audio directory not found: {audio_root}")

    candidates = (
        REPO_ROOT / "data" / "ESC-50" / "audio",
        REPO_ROOT / "data" / "ESC-50-master" / "audio",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    expected = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"ESC-50 audio directory not found. Expected one of:\n{expected}"
    )


def resolve_manifest_audio(root: Path, relative_path: str, label: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a relative path under its dataset root")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes its dataset root: {relative_path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def read_manifest(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError(
                f"Manifest {path} must contain columns: {', '.join(required)}"
            )
        return list(reader)


def read_clips(path: Path, librispeech_root: Path) -> dict[str, Clip]:
    rows = read_manifest(path, ("clip_id", "audio", "transcript"))
    clips: dict[str, Clip] = {}
    for row in rows:
        clip_id = row["clip_id"].strip()
        transcript = row["transcript"]
        if not clip_id or not transcript.strip():
            raise ValueError(f"Invalid clip manifest row: {row}")
        if clip_id in clips:
            raise ValueError(f"Duplicate clip_id in {path}: {clip_id}")
        clips[clip_id] = Clip(
            clip_id=clip_id,
            audio_path=resolve_manifest_audio(
                librispeech_root, row["audio"], f"Speech audio for {clip_id}"
            ),
            transcript=transcript,
        )
    if len(clips) != EXPECTED_CLIPS:
        raise ValueError(
            f"{path} must contain exactly {EXPECTED_CLIPS} clips; found {len(clips)}"
        )
    return clips


def read_mixes(
    path: Path,
    esc50_audio_root: Path,
    clips: dict[str, Clip],
) -> list[NoiseMix]:
    rows = read_manifest(
        path,
        (
            "clip_id",
            "noise_class_id",
            "noise_category",
            "noise_audio",
            "snr_db",
            "seed",
        ),
    )
    mixes = []
    seen: set[tuple[str, int, float]] = set()
    categories: dict[int, str] = {}
    seeds: set[int] = set()
    counts: dict[tuple[int, float], set[str]] = {}

    for row in rows:
        clip_id = row["clip_id"].strip()
        if clip_id not in clips:
            raise ValueError(f"Mix manifest references unknown clip_id: {clip_id!r}")
        try:
            class_id = int(row["noise_class_id"])
            snr_db = float(row["snr_db"])
            seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid mix manifest row: {row}") from exc
        if class_id not in EXPECTED_CLASSES:
            raise ValueError(f"Unexpected ESC-50 noise class ID: {class_id}")
        if not math.isfinite(snr_db) or snr_db not in EXPECTED_SNRS:
            raise ValueError(
                f"Expected SNR values {EXPECTED_SNRS}; found {row['snr_db']!r}"
            )
        category = row["noise_category"].strip()
        if not category:
            raise ValueError(f"Missing noise category in mix row: {row}")
        previous_category = categories.setdefault(class_id, category)
        if previous_category != category:
            raise ValueError(
                f"ESC-50 class {class_id} has multiple category names in {path}"
            )

        key = (clip_id, class_id, snr_db)
        if key in seen:
            raise ValueError(f"Duplicate mix manifest entry: {key}")
        seen.add(key)
        counts.setdefault((class_id, snr_db), set()).add(clip_id)
        seeds.add(seed)
        mixes.append(
            NoiseMix(
                clip_id=clip_id,
                class_id=class_id,
                category=category,
                audio_path=resolve_manifest_audio(
                    esc50_audio_root,
                    row["noise_audio"],
                    f"Noise audio for class {class_id}",
                ),
                snr_db=snr_db,
                seed=seed,
            )
        )

    if len(categories) != len(EXPECTED_CLASSES):
        raise ValueError(
            f"{path} must contain all 50 ESC-50 classes; found {len(categories)}"
        )
    if len(seeds) != 1:
        raise ValueError(f"{path} must use one recorded seed; found {sorted(seeds)}")
    expected_keys = {
        (class_id, snr_db)
        for class_id in EXPECTED_CLASSES
        for snr_db in EXPECTED_SNRS
    }
    if set(counts) != expected_keys:
        raise ValueError(f"{path} does not cover every ESC-50 class and SNR")
    incomplete = [
        key
        for key in sorted(expected_keys)
        if counts[key] != set(clips)
    ]
    if incomplete:
        raise ValueError(
            f"{path} must contain one mix for each clip/class/SNR; "
            f"incomplete groups: {incomplete[:5]}"
        )
    expected_mix_count = EXPECTED_CLIPS * len(EXPECTED_CLASSES) * len(EXPECTED_SNRS)
    if len(mixes) != expected_mix_count:
        raise ValueError(
            f"{path} must contain exactly {expected_mix_count} mix entries"
        )
    return mixes


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {path}")
    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    return mono, int(sample_rate)


def load_speech_16khz(path: Path) -> np.ndarray:
    speech, sample_rate = load_audio(path)
    if sample_rate != SAMPLE_RATE:
        speech = resample_noise(speech, sample_rate, SAMPLE_RATE)
    return np.ascontiguousarray(speech, dtype=np.float32)


def canonicalize_models(requested: list[str]) -> list[str]:
    canonical = []
    for model in requested:
        normalized = MODEL_ALIASES.get(model, model)
        if normalized not in DEFAULT_MODELS:
            raise ValueError(
                f"Unknown model {model!r}; choose from "
                f"{', '.join((*DEFAULT_MODELS, *MODEL_ALIASES))}"
            )
        if normalized not in canonical:
            canonical.append(normalized)
    if not canonical:
        raise ValueError("No model matches the requested --models")
    return canonical


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device(device_name)


def load_whisper_decoder(
    model_slug: str,
    device: torch.device,
) -> tuple[Callable[[np.ndarray], str], dict[str, str]]:
    whisper = importlib.import_module("whisper")
    print(f"whisper version={whisper.__version__} file={whisper.__file__}")
    model = whisper.load_model(model_slug, device=device)

    def transcribe(audio: np.ndarray) -> str:
        result = model.transcribe(
            audio,
            language="en",
            fp16=device.type == "cuda",
        )
        return result["text"][1:]

    return transcribe, {
        "whisper_version": str(whisper.__version__),
        "whisper_file": str(whisper.__file__),
    }


def load_ctc_decoder(
    model_slug: str,
    device: torch.device,
) -> tuple[Callable[[np.ndarray], str], dict[str, str]]:
    model_id = CTC_MODEL_IDS[model_slug]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id).to(device)
    model.eval()

    def transcribe(audio: np.ndarray) -> str:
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
            logits = model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return processor.batch_decode(predicted_ids)[0]

    return transcribe, {"model_id": model_id}


def load_decoder(
    model_slug: str,
    device: torch.device,
) -> tuple[Callable[[np.ndarray], str], dict[str, str]]:
    if model_slug in WHISPER_MODELS:
        return load_whisper_decoder(model_slug, device)
    return load_ctc_decoder(model_slug, device)


def normalize_text(text: str) -> str:
    return jiwer.RemovePunctuation()(jiwer.ToUpperCase()(text))


def add_result(
    counts: Counts,
    hypothesis: str,
    reference: str,
    editdistance_module: Any,
) -> None:
    normalized_hypothesis = normalize_text(hypothesis)
    normalized_reference = normalize_text(reference)
    hypothesis_words = normalized_hypothesis.split()
    reference_words = normalized_reference.split()
    if not reference_words:
        raise ValueError("Reference transcript has no words after normalization")
    counts.num_utterances += 1
    counts.num_edits += int(
        editdistance_module.eval(hypothesis_words, reference_words)
    )
    counts.num_reference_words += len(reference_words)


def build_row(
    model: str,
    family: str,
    condition: str,
    counts: Counts,
    snr_db: float | None = None,
    class_id: int | str = "all",
    category: str = "all",
) -> dict[str, object]:
    return {
        "model": model,
        "family": family,
        "condition": condition,
        "snr_db": "" if snr_db is None else int(snr_db),
        "noise_class_id": class_id,
        "noise_category": category,
        "num_utterances": counts.num_utterances,
        "num_edits": counts.num_edits,
        "num_reference_words": counts.num_reference_words,
        "wer": counts.wer,
    }


def evaluate_model(
    model_slug: str,
    clips: dict[str, Clip],
    mixes: list[NoiseMix],
    speech_audio: dict[str, np.ndarray],
    noise_audio: dict[Path, tuple[np.ndarray, int]],
    device: torch.device,
    editdistance_module: Any,
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    family = "whisper" if model_slug in WHISPER_MODELS else "ctc"
    decode, decoder_metadata = load_decoder(model_slug, device)
    rows: list[dict[str, object]] = []
    summary: dict[str, Any] = {}

    logging.info("[%s] clean: transcribing %d utterances", model_slug, len(clips))
    clean_counts = Counts()
    for clip in clips.values():
        add_result(
            clean_counts,
            decode(speech_audio[clip.clip_id]),
            clip.transcript,
            editdistance_module,
        )
    rows.append(
        build_row(model_slug, family, "clean", clean_counts)
    )
    summary["clean_wer"] = clean_counts.wer
    logging.info(
        "[%s] clean WER=%.6f (%d/%d edits/words)",
        model_slug,
        clean_counts.wer,
        clean_counts.num_edits,
        clean_counts.num_reference_words,
    )

    mixes_by_snr: dict[float, list[NoiseMix]] = {
        snr_db: [mix for mix in mixes if mix.snr_db == snr_db]
        for snr_db in EXPECTED_SNRS
    }
    noisy_summary = {}
    for snr_db in EXPECTED_SNRS:
        snr_mixes = mixes_by_snr[snr_db]
        logging.info(
            "[%s] noisy SNR=%s dB: transcribing %d mixes",
            model_slug,
            int(snr_db),
            len(snr_mixes),
        )
        overall = Counts()
        per_class = {class_id: Counts() for class_id in EXPECTED_CLASSES}
        class_categories: dict[int, str] = {}
        for mix in snr_mixes:
            speech = speech_audio[mix.clip_id]
            noise, noise_sample_rate = noise_audio[mix.audio_path]
            noisy = mix_audio(
                speech,
                noise,
                mix.snr_db,
                SAMPLE_RATE,
                noise_sample_rate,
            )
            hypothesis = decode(noisy)
            reference = clips[mix.clip_id].transcript
            add_result(overall, hypothesis, reference, editdistance_module)
            add_result(
                per_class[mix.class_id],
                hypothesis,
                reference,
                editdistance_module,
            )
            class_categories[mix.class_id] = mix.category

        rows.append(
            build_row(
                model_slug,
                family,
                "noisy",
                overall,
                snr_db=snr_db,
            )
        )
        for class_id in EXPECTED_CLASSES:
            rows.append(
                build_row(
                    model_slug,
                    family,
                    "noisy",
                    per_class[class_id],
                    snr_db=snr_db,
                    class_id=class_id,
                    category=class_categories[class_id],
                )
            )
        noisy_summary[str(int(snr_db))] = overall.wer
        logging.info(
            "[%s] noisy SNR=%s dB WER=%.6f (%d/%d edits/words)",
            model_slug,
            int(snr_db),
            overall.wer,
            overall.num_edits,
            overall.num_reference_words,
        )

    summary["noisy_wer_by_snr"] = noisy_summary
    summary["decoder"] = decoder_metadata
    return rows, summary


def read_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(
                f"Existing CSV {path} has an incompatible schema; expected "
                f"{','.join(CSV_FIELDS)}"
            )
        return list(reader)


def write_csv_atomic(
    path: Path,
    rows: list[dict[str, object]],
    processed_models: set[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = read_existing_rows(path)
    retained = [
        row for row in existing_rows if row["model"] not in processed_models
    ]
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(retained)
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(data, stream, indent=2)
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_editdistance() -> Any:
    try:
        return importlib.import_module("editdistance")
    except ImportError as exc:
        raise RuntimeError(
            "The 'editdistance' package is required for upstream-compatible "
            "WER calculation. Install it with: python -m pip install editdistance"
        ) from exc


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    models = canonicalize_models(args.models)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)

    editdistance_module = load_editdistance()
    results_dir = resolve_path(args.results_dir)
    clip_manifest = results_dir / "clip_list.csv"
    mix_manifest = results_dir / "mix_list.csv"
    librispeech_root = resolve_librispeech_root(args.librispeech_root)
    esc50_audio_root = resolve_esc50_audio_root(args.esc50_root)

    clips = read_clips(clip_manifest, librispeech_root)
    mixes = read_mixes(mix_manifest, esc50_audio_root, clips)
    speech_audio = {
        clip_id: load_speech_16khz(clip.audio_path)
        for clip_id, clip in clips.items()
    }
    noise_audio = {
        path: load_audio(path)
        for path in {mix.audio_path for mix in mixes}
    }

    result_rows: list[dict[str, object]] = []
    summaries: dict[str, Any] = {}
    whisper_metadata: dict[str, str] | None = None
    for model_slug in models:
        family = "whisper" if model_slug in WHISPER_MODELS else "ctc"
        logging.info("Starting %s model %s on %s", family, model_slug, device)
        rows, summary = evaluate_model(
            model_slug,
            clips,
            mixes,
            speech_audio,
            noise_audio,
            device,
            editdistance_module,
        )
        result_rows.extend(rows)
        summaries[model_slug] = summary
        if family == "whisper":
            whisper_metadata = {
                "whisper_version": summary["decoder"]["whisper_version"],
                "whisper_file": summary["decoder"]["whisper_file"],
            }
        del summary

    output_csv = results_dir / "wer_noise.csv"
    write_csv_atomic(output_csv, result_rows, set(models))
    state = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processed_models": models,
        "device": device.type,
        "clip_manifest": str(clip_manifest.resolve()),
        "mix_manifest": str(mix_manifest.resolve()),
        "librispeech_root": str(librispeech_root),
        "esc50_audio_root": str(esc50_audio_root),
        "mix_seed": mixes[0].seed,
        "decoding": {
            "whisper": {
                "language": "en",
                "fp16": device.type == "cuda",
                "strip_leading_character": True,
            },
            "ctc": {
                "method": "greedy argmax then processor.batch_decode",
                "language_model": False,
                "sample_rate": SAMPLE_RATE,
            },
            "batch_size": 1,
            "inference_mode": "torch.inference_mode for CTC; serial Whisper transcribe",
            "audio": "mono 16 kHz; mixes generated in memory from manifest paths",
            "mixing": (
                "scripts.prepare_data.mix_audio and resample_noise; "
                "manifest noise selections and seeds"
            ),
            "normalization": "jiwer.ToUpperCase then jiwer.RemovePunctuation",
            "metric": (
                "sum(editdistance.eval(hypothesis_words, reference_words)) "
                "/ sum(reference_word_count)"
            ),
            "summary": summaries,
        },
        "versions": {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "jiwer": importlib.metadata.version("jiwer"),
            "editdistance": importlib.metadata.version("editdistance"),
            "numpy": str(np.__version__),
        },
    }
    if whisper_metadata is not None:
        state.update(whisper_metadata)
    write_json_atomic(results_dir / "wer_noise_run.json", state)

    for model_slug in models:
        summary = summaries[model_slug]
        noisy = summary["noisy_wer_by_snr"]
        logging.info(
            "Summary %s: clean WER=%.6f; noisy WER -10 dB=%.6f, "
            "+20 dB=%.6f",
            model_slug,
            summary["clean_wer"],
            noisy["-10"],
            noisy["20"],
        )
    logging.info("Updated %s", output_csv)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    raise SystemExit(main())
