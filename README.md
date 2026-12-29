# Whisper-AT

**Advanced Machine Learning Project 2026/27**

by Elena Zen and Matteo Cervini

## Objective

Reduced CPU-only reproduction of the paper *Whisper-AT* (Interspeech 2023).
The project addresses two questions:

1. **ESC-50 classification and layer-wise probing:** how much class-relevant
   information is contained in each Whisper encoder layer, and how do the TLTR
   layers and classification heads of the paper perform?
2. **Noise-robust speech recognition:** how much does Whisper degrade, compared
   with wav2vec2 CTC models, when speech is mixed with ESC-50 noise at
   different SNRs?

The reproduction is intentionally smaller than the paper. AudioSet, Whisper
fine-tuning, and the full LibriSpeech evaluation are out of scope.
Whisper-Large is considered only for probing, and only if feature extraction
is feasible on CPU; results for the other models are taken from the paper, not
reproduced.

## Experiments

| Experiment | Data | Models | Output tables |
|---|---|---|---|
| ESC-50 probing and classification | All 2000 ESC-50 clips, 5-fold CV | Whisper `tiny.en`, `base.en`, `small.en`; comparison `wav2vec2-base-960h`, `wav2vec2-large-robust-ft-swbd-300h` | `probing_layers.csv`, `heads_esc50.csv`, `per_class_f1.csv` |
| Noise-robust WER | 5 LibriSpeech `test-clean` clips, clean + 50 ESC-50 noise classes at SNR -10 and +20 dB (250 mixes per SNR) | Whisper models and CTC comparison models | `wer_noise.csv` |

The LibriSpeech subset uses 5 clips instead of the upstream 40 to fit the CPU
budget. Mixed audio is generated on the fly from the recorded seed and
manifest; only manifests and result tables are stored in `results/`.

## Repository layout

```text
scripts/       data preparation, feature extraction, training, WER
third_party/   vendored Whisper-AT code and upstream patch
data/          datasets (ignored by git)
features/      extracted features (ignored by git)
results/       manifests and result tables
```

## Usage

Install dependencies and place the datasets under `data/`:

- ESC-50 in `data/ESC-50-master/` (`audio/` and `meta/esc50.csv`);
- LibriSpeech `test-clean` in `data/LibriSpeech/test-clean/`.

```powershell
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/extract_features.py --model tiny.en
```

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
tables. Training, feature extraction, and WER computation stay in the scripts
so that results are reproducible from the command line.

## Differences from the paper

- Models: Whisper `tiny.en`, `base.en`, `small.en` for the main experiments;
  comparison models `facebook/wav2vec2-base-960h` and
  `facebook/wav2vec2-large-robust-ft-swbd-300h`. All models share the same
  comparison, without size pairing; parameter counts are reported in tables.
- WER: 5 LibriSpeech clips instead of 40, SNR -10 and +20 dB only.
- AudioSet is not reproduced; its numbers are cited from the paper.
