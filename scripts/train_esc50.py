# use: python scripts/train_esc50.py --task probing

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SRC = REPO_ROOT / "third_party" / "whisper_at" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

import whisper
from whisper_at_train.models import TLTR


CLASS_COUNT = 50
FOLDS = (1, 2, 3, 4, 5)
SEED = 0
BATCH_SIZE = 48
HEAD_LEARNING_RATE = 5e-4
HEAD_EPOCHS = 30
PROBING_FIELDS = (
    "model",
    "fold",
    "layer",
    "feature_dim",
    "accuracy",
    *(f"f1_class_{class_id}" for class_id in range(CLASS_COUNT)),
)
HEAD_FIELDS = ("model", "mode", "fold", "accuracy", "macro_f1")
PER_CLASS_FIELDS = (
    "model",
    "mode",
    "fold",
    "class_id",
    "category",
    "f1_score",
)
TLTR_MODE_PATTERNS = (
    re.compile(r"(?:mean|last|wa)_mlp"),
    re.compile(r"(?:mean|last|wa)_tr_[1-9]\d*"),
    re.compile(r"wa_down_tr_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_tr_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_double_direct_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_triple_direct_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_double_down_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_triple_down_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_double_intermediate_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_triple_intermediate_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
    re.compile(r"lw_down_tr_[1-9]\d*_[1-9]\d*_[1-9]\d*"),
)


@dataclass
class FeatureRun:
    slug: str
    family: str
    path: Path
    features: np.ndarray
    feature_indices: np.ndarray
    targets: np.ndarray
    folds: np.ndarray
    categories: dict[int, str]
    feature_dim: int
    n_layer: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe available ESC-50 features and train Whisper TLTR heads."
    )
    parser.add_argument(
        "--task",
        choices=("probing", "heads", "all"),
        default="probing",
        help="Task to run (default: probing)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Feature-run directory slugs to process (default: all usable runs)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        help="TLTR modes to train; required for --task heads or --task all",
    )
    parser.add_argument(
        "--loss",
        choices=("ce", "bce"),
        default="ce",
        help="Head loss (default: ce; bce uses one-hot targets)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Training device (default: cpu)",
    )
    args = parser.parse_args()
    if args.task in ("heads", "all") and not args.modes:
        parser.error("--modes is required for --task heads or --task all")
    if args.task == "probing" and args.modes:
        parser.error("--modes can only be used with --task heads or --task all")
    if args.modes:
        for mode in args.modes:
            if not any(pattern.fullmatch(mode) for pattern in TLTR_MODE_PATTERNS):
                parser.error(f"Unsupported TLTR mode: {mode}")
    return args


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device(device_name)


def resolve_metadata_path() -> Path:
    candidates = (
        REPO_ROOT / "data" / "ESC-50" / "meta" / "esc50.csv",
        REPO_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"ESC-50 metadata not found; expected one of:\n{expected}"
    )


def load_metadata(path: Path) -> tuple[dict[str, dict[str, Any]], dict[int, str]]:
    metadata: dict[str, dict[str, Any]] = {}
    categories: dict[int, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "target", "fold", "category"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"ESC-50 metadata at {path} must contain "
                "filename,target,fold,category"
            )
        for row in reader:
            filename = row["filename"]
            target = int(row["target"])
            fold = int(row["fold"])
            category = row["category"]
            if not filename or not 0 <= target < CLASS_COUNT or fold not in FOLDS:
                raise ValueError(f"Invalid ESC-50 metadata row: {row}")
            if filename in metadata:
                raise ValueError(f"Duplicate ESC-50 filename in metadata: {filename}")
            if target in categories and categories[target] != category:
                raise ValueError(
                    f"ESC-50 target {target} maps to multiple categories"
                )
            metadata[filename] = {
                "target": target,
                "fold": fold,
                "category": category,
            }
            categories[target] = category
    if set(categories) != set(range(CLASS_COUNT)):
        raise ValueError(
            f"ESC-50 metadata must define all {CLASS_COUNT} classes"
        )
    return metadata, categories


def _close_memmap(array: np.ndarray | None) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


def load_feature_run(
    run_dir: Path,
    family: str,
    metadata: dict[str, dict[str, Any]],
    categories: dict[int, str],
) -> FeatureRun:
    run_path = run_dir / "run.json"
    features_path = run_dir / "features.npy"
    progress_path = run_dir / "progress.npy"
    manifest_path = run_dir / "manifest.csv"
    for path in (run_path, features_path, progress_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required run file: {path}")

    with run_path.open("r", encoding="utf-8") as stream:
        run_info = json.load(stream)
    if not isinstance(run_info, dict):
        raise ValueError(f"{run_path} must contain a JSON object")
    if run_info.get("dtype") != "float16":
        raise ValueError(f"{run_path} does not declare float16 features")

    features: np.ndarray | None = None
    progress: np.ndarray | None = None
    try:
        features = np.load(features_path, mmap_mode="r")
        progress = np.load(progress_path, mmap_mode="r")
        if features.dtype != np.float16:
            raise ValueError(f"{features_path} must have dtype float16")
        if list(features.shape) != run_info.get("shape"):
            raise ValueError(
                f"{features_path} shape {features.shape} does not match "
                f"run.json shape {run_info.get('shape')}"
            )
        if progress.dtype != np.uint8 or progress.shape != (features.shape[0],):
            raise ValueError(
                f"{progress_path} must be uint8 with length {features.shape[0]}"
            )
        if not np.all(progress == 1):
            completed = int(np.count_nonzero(progress == 1))
            raise ValueError(
                f"run is incomplete: progress marks {completed}/{len(progress)} "
                "clips complete"
            )

        if family == "whisper":
            if features.ndim != 4 or features.shape[2] != 25:
                raise ValueError(
                    "Whisper features must have shape [N, n_layer, 25, dim]"
                )
        elif features.ndim != 3:
            raise ValueError("SSL features must have shape [N, n_layer, dim]")

        feature_count, n_layer = features.shape[:2]
        feature_dim = features.shape[-1]
        feature_indices = np.full(feature_count, -1, dtype=np.int64)
        targets = np.full(feature_count, -1, dtype=np.int64)
        folds = np.full(feature_count, -1, dtype=np.int64)
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not {
                "audio",
                "feature_index",
            }.issubset(reader.fieldnames):
                raise ValueError(
                    f"{manifest_path} must contain audio and feature_index"
                )
            manifest_rows = list(reader)
        if len(manifest_rows) != feature_count:
            raise ValueError(
                f"{manifest_path} has {len(manifest_rows)} rows; "
                f"features.npy has {feature_count} entries"
            )

        seen_audio: set[str] = set()
        for row in manifest_rows:
            index = int(row["feature_index"])
            filename = Path(row["audio"]).name
            if not 0 <= index < feature_count or feature_indices[index] != -1:
                raise ValueError(
                    f"{manifest_path} has an invalid or duplicate feature_index: "
                    f"{index}"
                )
            if filename in seen_audio:
                raise ValueError(
                    f"{manifest_path} maps audio more than once: {filename}"
                )
            record = metadata.get(filename)
            if record is None:
                raise ValueError(
                    f"Manifest audio {filename!r} is absent from ESC-50 metadata"
                )
            seen_audio.add(filename)
            feature_indices[index] = index
            targets[index] = record["target"]
            folds[index] = record["fold"]

        if np.any(feature_indices < 0) or np.any(targets < 0) or np.any(folds < 1):
            raise ValueError(f"{manifest_path} does not map every feature")
        if set(folds.tolist()) != set(FOLDS):
            raise ValueError(
                f"{manifest_path} does not contain usable samples from all folds"
            )

        return FeatureRun(
            slug=run_dir.name,
            family=family,
            path=run_dir,
            features=features,
            feature_indices=feature_indices,
            targets=targets,
            folds=folds,
            categories=categories,
            feature_dim=feature_dim,
            n_layer=n_layer,
        )
    except (OSError, ValueError, KeyError, TypeError):
        _close_memmap(features)
        raise
    finally:
        _close_memmap(progress)


def discover_runs(
    models_filter: list[str] | None,
    metadata: dict[str, dict[str, Any]],
    categories: dict[int, str],
) -> list[FeatureRun]:
    roots = (
        ("whisper", REPO_ROOT / "features" / "esc50"),
        ("ssl", REPO_ROOT / "features" / "esc50_ssl"),
    )
    requested = set(models_filter or [])
    found: set[str] = set()
    runs = []
    for family, root in roots:
        if not root.is_dir():
            logging.warning("Feature directory is missing: %s", root)
            continue
        for run_dir in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
            if not run_dir.is_dir():
                continue
            found.add(run_dir.name)
            if requested and run_dir.name not in requested:
                continue
            try:
                run = load_feature_run(run_dir, family, metadata, categories)
            except (FileNotFoundError, OSError, ValueError, KeyError, TypeError) as error:
                logging.warning("Skipping unusable feature run %s: %s", run_dir, error)
                continue
            logging.info(
                "Using %s run %s: shape=%s",
                family,
                run.slug,
                tuple(run.features.shape),
            )
            runs.append(run)
    if requested:
        for missing in sorted(requested - found):
            logging.warning("Requested model run was not found: %s", missing)
    return runs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _layer_matrix(run: FeatureRun, positions: np.ndarray, layer: int) -> np.ndarray:
    feature_indices = run.feature_indices[positions]
    values = np.asarray(run.features[feature_indices, layer], dtype=np.float32)
    if run.family == "whisper":
        values = values.mean(axis=1)
    return np.ascontiguousarray(values, dtype=np.float32)


def run_probing(run: FeatureRun) -> list[dict[str, Any]]:
    rows = []
    all_positions = np.arange(len(run.targets))
    for fold in FOLDS:
        test_positions = all_positions[run.folds == fold]
        train_positions = all_positions[run.folds != fold]
        if not len(test_positions) or not len(train_positions):
            raise ValueError(f"Model {run.slug} has an empty split for fold {fold}")
        y_train = run.targets[train_positions]
        y_test = run.targets[test_positions]
        for layer in range(run.n_layer):
            classifier = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(),
                            learning_rate="adaptive",
                            learning_rate_init=1e-3,
                            max_iter=5000,
                            random_state=0,
                        ),
                    ),
                ]
            )
            classifier.fit(
                _layer_matrix(run, train_positions, layer),
                y_train,
            )
            predictions = classifier.predict(
                _layer_matrix(run, test_positions, layer)
            )
            class_f1 = f1_score(
                y_test,
                predictions,
                labels=range(CLASS_COUNT),
                average=None,
                zero_division=0,
            )
            row: dict[str, Any] = {
                "model": run.slug,
                "fold": fold,
                "layer": layer + 1,
                "feature_dim": run.feature_dim,
                "accuracy": accuracy_score(y_test, predictions),
            }
            row.update(
                {
                    f"f1_class_{class_id}": float(class_f1[class_id])
                    for class_id in range(CLASS_COUNT)
                }
            )
            rows.append(row)
            logging.info(
                "Probing model=%s fold=%d layer=%d accuracy=%.4f",
                run.slug,
                fold,
                layer + 1,
                row["accuracy"],
            )
    return rows


class WhisperFeatureDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        feature_indices: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        self.features = features
        self.feature_indices = feature_indices
        self.targets = targets

    def __len__(self) -> int:
        return len(self.feature_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature_index = int(self.feature_indices[index])
        values = np.array(self.features[feature_index], dtype=np.float32, copy=True)
        return (
            torch.from_numpy(values),
            torch.tensor(int(self.targets[index]), dtype=torch.long),
        )


def evaluate_head(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets = []
    with torch.inference_mode():
        for features, labels in loader:
            logits = model(features.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def run_head_mode(
    run: FeatureRun,
    mode: str,
    loss_name: str,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    head_rows = []
    per_class_rows = []
    all_positions = np.arange(len(run.targets))
    pin_memory = device.type == "cuda"
    for fold in FOLDS:
        train_positions = all_positions[run.folds != fold]
        test_positions = all_positions[run.folds == fold]
        if not len(test_positions) or not len(train_positions):
            raise ValueError(f"Model {run.slug} has an empty split for fold {fold}")

        seed_everything(SEED)
        train_dataset = WhisperFeatureDataset(
            run.features,
            run.feature_indices[train_positions],
            run.targets[train_positions],
        )
        test_dataset = WhisperFeatureDataset(
            run.features,
            run.feature_indices[test_positions],
            run.targets[test_positions],
        )
        generator = torch.Generator()
        generator.manual_seed(SEED)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            pin_memory=pin_memory,
        )

        model = TLTR(
            label_dim=CLASS_COUNT,
            n_layer=run.n_layer,
            rep_dim=run.feature_dim,
            mode=mode,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=HEAD_LEARNING_RATE,
            weight_decay=5e-7,
            betas=(0.95, 0.999),
        )
        criterion: torch.nn.Module
        if loss_name == "ce":
            criterion = torch.nn.CrossEntropyLoss()
        else:
            criterion = torch.nn.BCEWithLogitsLoss()

        for epoch in range(HEAD_EPOCHS):
            model.train()
            for features, labels in train_loader:
                features = features.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss_targets = (
                    F.one_hot(labels, num_classes=CLASS_COUNT).float()
                    if loss_name == "bce"
                    else labels
                )
                loss = criterion(logits, loss_targets)
                loss.backward()
                optimizer.step()
            logging.info(
                "Head model=%s mode=%s fold=%d epoch=%d/%d loss=%.5f",
                run.slug,
                mode,
                fold,
                epoch + 1,
                HEAD_EPOCHS,
                float(loss.detach().cpu()),
            )

        y_true, y_pred = evaluate_head(model, test_loader, device)
        class_f1 = f1_score(
            y_true,
            y_pred,
            labels=range(CLASS_COUNT),
            average=None,
            zero_division=0,
        )
        head_rows.append(
            {
                "model": run.slug,
                "mode": mode,
                "fold": fold,
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(
                    y_true,
                    y_pred,
                    labels=range(CLASS_COUNT),
                    average="macro",
                    zero_division=0,
                ),
            }
        )
        per_class_rows.extend(
            {
                "model": run.slug,
                "mode": mode,
                "fold": fold,
                "class_id": class_id,
                "category": run.categories[class_id],
                "f1_score": float(class_f1[class_id]),
            }
            for class_id in range(CLASS_COUNT)
        )
        logging.info(
            "Head model=%s mode=%s fold=%d accuracy=%.4f",
            run.slug,
            mode,
            fold,
            head_rows[-1]["accuracy"],
        )
    return head_rows, per_class_rows


def read_existing_rows(path: Path, fieldnames: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fieldnames:
            raise ValueError(
                f"Existing CSV {path} has an incompatible schema; expected "
                f"{','.join(fieldnames)}"
            )
        return list(reader)


def merge_csv_atomic(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    replace_keys: set[tuple[str, ...]],
) -> None:
    if not rows:
        return
    existing_rows = read_existing_rows(path, fieldnames)
    retained = [
        row
        for row in existing_rows
        if tuple(row[field] for field in key_fields) not in replace_keys
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(retained)
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    print(f"whisper version={whisper.__version__} file={whisper.__file__}")

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    seed_everything(SEED)
    metadata_path = resolve_metadata_path()
    metadata, categories = load_metadata(metadata_path)
    runs = discover_runs(args.models, metadata, categories)

    try:
        if args.task == "heads":
            head_runs = [
                run
                for run in runs
                if run.family == "whisper" and run.slug.endswith(".en")
            ]
            if not head_runs:
                raise RuntimeError(
                    "No complete Whisper .en feature run is available for heads"
                )
        elif args.task == "all":
            if not runs:
                raise RuntimeError(
                    "No complete feature run is available for any requested task"
                )
            head_runs = [
                run
                for run in runs
                if run.family == "whisper" and run.slug.endswith(".en")
            ]
            if not head_runs:
                logging.warning(
                    "No complete Whisper .en feature run is available; "
                    "skipping the heads task"
                )
        else:
            if not runs:
                raise RuntimeError(
                    "No complete feature run is available for probing"
                )
            head_runs = []

        probing_rows: list[dict[str, Any]] = []
        probed_models: set[str] = set()
        if args.task in ("probing", "all"):
            for run in runs:
                probing_rows.extend(run_probing(run))
                probed_models.add(run.slug)
            merge_csv_atomic(
                REPO_ROOT / "results" / "probing_layers.csv",
                PROBING_FIELDS,
                probing_rows,
                ("model",),
                {(model,) for model in probed_models},
            )

        head_rows: list[dict[str, Any]] = []
        per_class_rows: list[dict[str, Any]] = []
        processed_model_modes: set[tuple[str, str]] = set()
        if args.task in ("heads", "all"):
            for run in head_runs:
                for mode in args.modes:
                    mode_head_rows, mode_class_rows = run_head_mode(
                        run, mode, args.loss, device
                    )
                    head_rows.extend(mode_head_rows)
                    per_class_rows.extend(mode_class_rows)
                    processed_model_modes.add((run.slug, mode))
            merge_csv_atomic(
                REPO_ROOT / "results" / "heads_esc50.csv",
                HEAD_FIELDS,
                head_rows,
                ("model", "mode"),
                processed_model_modes,
            )
            merge_csv_atomic(
                REPO_ROOT / "results" / "per_class_f1.csv",
                PER_CLASS_FIELDS,
                per_class_rows,
                ("model", "mode"),
                processed_model_modes,
            )

        state = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task": args.task,
            "models_filter": args.models,
            "models_discovered": [run.slug for run in runs],
            "feature_runs": [
                {
                    "slug": run.slug,
                    "family": run.family,
                    "shape": list(run.features.shape),
                }
                for run in runs
            ],
            "models_probed": sorted(probed_models),
            "model_modes_trained": [
                {"model": model, "mode": mode}
                for model, mode in sorted(processed_model_modes)
            ],
            "modes": args.modes,
            "loss": args.loss,
            "device": device.type,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": HEAD_LEARNING_RATE,
            "epochs": HEAD_EPOCHS,
            "adam_weight_decay": 5e-7,
            "adam_betas": [0.95, 0.999],
            "whisper_version": whisper.__version__,
            "whisper_file": whisper.__file__,
            "metadata_file": str(metadata_path),
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "sklearn_version": sklearn.__version__,
        }
        write_json_atomic(REPO_ROOT / "results" / "train_esc50_run.json", state)
        logging.info("Training outputs updated under %s", REPO_ROOT / "results")
    finally:
        for run in runs:
            _close_memmap(run.features)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
