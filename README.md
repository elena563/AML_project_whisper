# Whisper-AT

**Advanced Machine Learning Project 2026/27**

by Elena Zen and Matteo Cervini

## Objective

CPU-first reproduction of the paper *Whisper-AT* (Interspeech 2023); large
feature extraction can use a CUDA device when available.
The project addresses two questions:

1. **ESC-50 classification and layer-wise probing:** how much class-relevant
   information is contained in each Whisper encoder layer, and how do the TLTR
   layers and classification heads of the paper perform?
2. **Noise-robust speech recognition:** how much does Whisper degrade, compared
   with wav2vec2 CTC models, when speech is mixed with ESC-50 noise at
   different SNRs?

The reproduction is intentionally smaller than the paper. AudioSet, Whisper
fine-tuning, and the full Librispeech evaluation are out of scope. Whisper
`large-v1` is planned for ESC-50 probing and noise-robust WER(word exact rate), not fine-tuning.
Large feature extraction and WER evaluation can run with `--device cuda`.

## Experiments

| Experiment | Data | Models | Output tables |
|---|---|---|---|
| ESC-50 probing and classification | All 2000 ESC-50 clips, 5-fold CV | Whisper `tiny.en`, `base.en`, `small.en`, `large-v1`; comparison `wav2vec2-base-960h`, `wav2vec2-large-robust-ft-swbd-300h`, `hubert-large-ls960-ft`, `hubert-xlarge` (`hubert-xlarge-ls960-ft`) | `probing_layers.csv`, `heads_esc50.csv`, `per_class_f1.csv` |
| Noise-robust WER | 5 Librispeech `test-clean` clips, clean + 50 ESC-50 noise classes at SNR -10 and +20 dB (250 mixes per SNR) | Whisper models including planned `large-v1`, plus CTC comparison models: wav2vec2 Base, wav2vec2 robust Large, HuBERT-Large and `hubert-xlarge` | `wer_noise.csv` |

The Librispeech subset uses 5 clips instead of the upstream 40 to fit the CPU
budget. Mixed audio is generated on the fly from the recorded seed and
manifest; only manifests and result tables are stored in `results/`.

## Repository layout

```text
scripts/       data preparation, feature extraction, training, WER evaluation
third_party/   vendored Whisper-AT code and upstream patch
data/          datasets (ignored by git)
features/      extracted features (ignored by git)
results/       manifests and result tables
```

## Usage

Install dependencies and place the datasets under `data/`:

- ESC-50 in `data/ESC-50-master/` (`audio/` and `meta/esc50.csv`);
- Librispeech `test-clean` in `data/Librispeech/test-clean/`.

```powershell
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/extract_features.py --model tiny.en
python scripts/extract_features_ssl.py --model wav2vec-base
python scripts/extract_features.py --model large-v1 --device cuda
python scripts/extract_features_ssl.py --model wav2vec-robust-large --device cuda
python scripts/extract_features_ssl.py --model hubert-xlarge --device cuda
python scripts/train_esc50.py --task probing
python scripts/train_esc50.py --task heads --models tiny.en --modes last_mlp
python scripts/wer_noise.py --device cuda
```

Both feature extractors accept `--device cpu|cuda` and default to CPU.
`extract_features.py` imports the vendored Whisper fork via `sys.path`.
`wer_noise.py` uses the installed `openai-whisper` package for the Whisper
branch: the vendored fork is encoder-only and has no decoder or `transcribe`
method. `train_esc50.py` does not add the fork to `sys.path`: it uses the
installed `openai-whisper` only for the `whisper.model` classes imported by
the vendored TLTR implementation.
`train_esc50.py` discovers complete Whisper and SSL feature runs, maps each
manifest filename to `meta/esc50.csv`, and uses the recorded fold rather than
assuming feature-row order. Probing writes per-fold/per-layer accuracy and
class F1 to `results/probing_layers.csv`. TLTR heads are limited to available
Whisper `.en` runs; `--modes` accepts TLTR mode names such as `last_mlp`,
`wa_mlp`, and parameterized modes such as `lw_tr_1_8`. Heads use 5-fold CV,
batch size 48, Adam at `5e-4`, and 30 epochs (default loss: cross-entropy).
Per-fold metrics go to `results/heads_esc50.csv`; per-class F1 goes to
`results/per_class_f1.csv`. Results are merged without removing rows for
unprocessed models/modes, and `results/train_esc50_run.json` records the run
configuration and Whisper version/path.

`wer_noise.py` accepts `--device cpu|cuda` (default: CPU) and writes
`results/wer_noise.csv`. The CSV records `model`, `family`, `condition`,
`snr_db`, `noise_class_id`, `noise_category`, `num_utterances`, `num_edits`,
`num_reference_words`, and aggregate `wer`; rows cover clean audio, noisy
audio by SNR, and noisy audio by class and SNR.

`extract_features.py` follows the upstream Whisper encoder extraction:
10-second window (1000 mel frames), all layer representations, drop of the
initial representation (`[1:]`), and mean pooling by 20 to 25 time steps. Each
ESC-50 clip yields a `[n_layer, 25, rep_dim]` fp16 tensor in one `features.npy`
memmap, with `progress.npy`, `manifest.csv`, and `run.json` for resuming.

A quick check of the fork, feature shapes, and TLTR forward pass:

```powershell
python scripts/smoke_test.py --model tiny.en --num-clips 5 --data-dir data/ESC-50-master/audio
```

## Notebook

`results.ipynb` is the presentation and analysis layer only: it reads the CSV
files in `results/` and the paper numbers, then builds figures and comparison
tables. Training and feature extraction stay in scripts so those results are
reproducible from the command line. WER computation also runs from a script
and writes `results/wer_noise.csv` for the notebook to read.

## Differences from the paper

- Models: Whisper `tiny.en`, `base.en`, `small.en` for the main experiments
  and `large-v1` for probing and planned WER, not fine-tuning;
  comparison models `facebook/wav2vec2-base-960h` and
  `facebook/wav2vec2-large-robust-ft-swbd-300h` and
  `facebook/hubert-large-ls960-ft` and `facebook/hubert-xlarge-ls960-ft` for
  CTC WER and ESC-50 probing. SSL model arguments use the aliases
  `wav2vec-base`, `wav2vec-robust-large`, `hubert-large`, and `hubert-xlarge`.
  All models share the same comparison, without size pairing;
  parameter counts are reported in tables.
- WER: 5 Librispeech clips instead of 40, SNR -10 and +20 dB only.
- AudioSet is not reproduced; its numbers are cited from the paper.
