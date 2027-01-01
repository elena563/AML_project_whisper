from __future__ import annotations

import argparse
import csv
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[1]
ESC50_CLASS_IDS = set(range(50))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic LibriSpeech and ESC-50 mix manifests."
    )
    parser.add_argument(
        "--librispeech-root",
        type=Path,
        default=REPO_ROOT / "data" / "LibriSpeech" / "test-clean",
        help="LibriSpeech test-clean directory",
    )
    parser.add_argument(
        "--esc50-root",
        type=Path,
        default=REPO_ROOT / "data" / "ESC-50-master",
        help="ESC-50 dataset directory containing audio/ and meta/esc50.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory for clip_list.csv and mix_list.csv",
    )
    parser.add_argument("--num-clips", type=int, default=10)
    parser.add_argument(
        "--snrs",
        type=float,
        nargs="+",
        default=[-10.0, 20.0],
        help="One or more signal-to-noise ratios in dB",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def read_transcripts(librispeech_root: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    transcript_files = sorted(
        librispeech_root.rglob("*.trans.txt"),
        key=lambda path: path.relative_to(librispeech_root).as_posix().casefold(),
    )
    if not transcript_files:
        raise FileNotFoundError(
            f"No LibriSpeech .trans.txt files found under {librispeech_root}"
        )

    for transcript_path in transcript_files:
        with transcript_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.strip().split(maxsplit=1)
                if not fields:
                    continue
                if len(fields) != 2:
                    raise ValueError(
                        f"Malformed transcript at {transcript_path}:{line_number}"
                    )

                utterance_id, text = fields
                previous_text = transcripts.get(utterance_id)
                if previous_text is not None:
                    raise ValueError(
                        f"Duplicate LibriSpeech transcript for {utterance_id}"
                    )
                transcripts[utterance_id] = text

    return transcripts


def list_speech_files(librispeech_root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in librispeech_root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".flac", ".wav"}
        ),
        key=lambda path: path.relative_to(librispeech_root).as_posix().casefold(),
    )


def build_clip_rows(
    librispeech_root: Path, num_clips: int
) -> list[dict[str, str]]:
    speech_files = list_speech_files(librispeech_root)
    if len(speech_files) < num_clips:
        raise ValueError(
            f"Requested {num_clips} LibriSpeech clips, found {len(speech_files)} "
            f"under {librispeech_root}"
        )

    transcripts = read_transcripts(librispeech_root)
    clip_rows = []
    for audio_path in speech_files[:num_clips]:
        clip_id = audio_path.stem
        if clip_id not in transcripts:
            raise FileNotFoundError(
                f"No LibriSpeech transcript found for {audio_path}"
            )
        clip_rows.append(
            {
                "clip_id": clip_id,
                "audio": audio_path.relative_to(librispeech_root).as_posix(),
                "transcript": transcripts[clip_id],
            }
        )
    return clip_rows


def read_noise_by_class(
    esc50_root: Path,
) -> tuple[Path, dict[int, list[Path]], dict[int, str]]:
    audio_root = esc50_root / "audio"
    metadata_path = esc50_root / "meta" / "esc50.csv"
    if not audio_root.is_dir():
        raise FileNotFoundError(f"ESC-50 audio directory not found: {audio_root}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"ESC-50 metadata not found: {metadata_path}")

    files_by_class: dict[int, list[Path]] = {}
    categories: dict[int, str] = {}
    missing_files = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = {"filename", "target", "category"}
        if reader.fieldnames is None or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"ESC-50 metadata must contain columns: "
                f"{', '.join(sorted(required_columns))}"
            )

        for row in reader:
            try:
                class_id = int(row["target"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid ESC-50 target value: {row.get('target')!r}"
                ) from exc

            filename = row["filename"]
            category = row["category"]
            if not filename or not category:
                raise ValueError(f"Invalid ESC-50 metadata row: {row}")

            category_name = categories.setdefault(class_id, category)
            if category_name != category:
                raise ValueError(
                    f"ESC-50 class {class_id} has multiple category names"
                )

            audio_path = audio_root / filename
            if not audio_path.is_file():
                missing_files.append(audio_path)
                continue
            files_by_class.setdefault(class_id, []).append(audio_path)

    if missing_files:
        sample = ", ".join(str(path) for path in missing_files[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_files)} ESC-50 audio file(s), including: {sample}"
        )

    missing_classes = sorted(ESC50_CLASS_IDS - files_by_class.keys())
    unexpected_classes = sorted(files_by_class.keys() - ESC50_CLASS_IDS)
    if missing_classes or unexpected_classes:
        raise ValueError(
            "ESC-50 metadata must cover classes 0 through 49; "
            f"missing={missing_classes}, unexpected={unexpected_classes}"
        )

    for class_files in files_by_class.values():
        class_files.sort(key=lambda path: path.name.casefold())

    return audio_root, files_by_class, categories


def choose_noise_files(
    files_by_class: dict[int, list[Path]], num_clips: int, seed: int
) -> dict[int, list[Path]]:
    rng = random.Random(seed)
    noise_by_class = {}
    for class_id in sorted(files_by_class):
        class_files = sorted(
            files_by_class[class_id], key=lambda path: path.name.casefold()
        )
        if len(class_files) < num_clips:
            raise ValueError(
                f"ESC-50 class {class_id} has {len(class_files)} noise clips; "
                f"need {num_clips}"
            )
        noise_by_class[class_id] = rng.sample(class_files, num_clips)
    return noise_by_class


def build_mix_rows(
    clip_rows: list[dict[str, str]],
    audio_root: Path,
    noise_by_class: dict[int, Path],
    categories: dict[int, str],
    snrs: list[float],
    seed: int,
) -> list[dict[str, str | int | float]]:
    mix_rows = []
    for clip_index, clip in enumerate(clip_rows):
        for class_id, noise_files in sorted(noise_by_class.items()):
            noise_path = noise_files[clip_index]
            for snr in snrs:
                mix_rows.append(
                    {
                        "clip_id": clip["clip_id"],
                        "noise_class_id": class_id,
                        "noise_category": categories[class_id],
                        "noise_audio": noise_path.relative_to(audio_root).as_posix(),
                        "snr_db": snr,
                        "seed": seed,
                    }
                )
    return mix_rows


def resample_noise(
    noise: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    if source_rate < 1 or target_rate < 1:
        raise ValueError("Sample rates must be positive")
    if source_rate == target_rate:
        return noise

    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(
        noise,
        target_rate // divisor,
        source_rate // divisor,
    ).astype(np.float32)


def mix_audio(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    speech_sample_rate: int,
    noise_sample_rate: int,
) -> np.ndarray:
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError("Speech and noise must be mono one-dimensional arrays")
    if speech.size == 0 or noise.size == 0:
        raise ValueError("Speech and noise must not be empty")
    if not math.isfinite(snr_db):
        raise ValueError("SNR must be finite")

    noise = resample_noise(noise, noise_sample_rate, speech_sample_rate)
    power_speech = float(np.mean(speech**2))
    power_noise = float(np.mean(noise**2))
    scale = (
        10 ** (-snr_db / 20)
        * math.sqrt(power_speech)
        / math.sqrt(max(power_noise, 1e-10))
    )

    if noise.size < speech.size:
        repeat_count = math.ceil(speech.size / noise.size)
        noise = np.tile(noise, repeat_count)
    noise = noise[: speech.size]

    return np.ascontiguousarray(speech + scale * noise, dtype=np.float32)


def write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, object]]
) -> None:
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
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    args = parse_args()
    if args.num_clips < 1:
        raise ValueError("--num-clips must be positive")
    if not args.snrs or any(not math.isfinite(snr) for snr in args.snrs):
        raise ValueError("--snrs must contain finite values")
    if len(set(args.snrs)) != len(args.snrs):
        raise ValueError("--snrs values must be unique")

    librispeech_root = resolve_path(args.librispeech_root)
    esc50_root = resolve_path(args.esc50_root)
    output_dir = resolve_path(args.output_dir)
    if not librispeech_root.is_dir():
        raise FileNotFoundError(
            f"LibriSpeech directory not found: {librispeech_root}"
        )

    clip_rows = build_clip_rows(librispeech_root, args.num_clips)
    audio_root, files_by_class, categories = read_noise_by_class(esc50_root)
    chosen_noise = choose_noise_files(files_by_class, args.num_clips, args.seed)
    mix_rows = build_mix_rows(
        clip_rows,
        audio_root,
        chosen_noise,
        categories,
        args.snrs,
        args.seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "clip_list.csv",
        ["clip_id", "audio", "transcript"],
        clip_rows,
    )
    write_csv(
        output_dir / "mix_list.csv",
        [
            "clip_id",
            "noise_class_id",
            "noise_category",
            "noise_audio",
            "snr_db",
            "seed",
        ],
        mix_rows,
    )
    print(
        f"Wrote {len(clip_rows)} clips and {len(mix_rows)} mix entries "
        f"to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
