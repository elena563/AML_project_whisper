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
`large-v1` is used for ESC-50 probing and noise-robust WER (word error rate),
not fine-tuning. Large feature extraction and WER evaluation can run with
`--device cuda`.

## Experiments

| Experiment | Data | Models | Output tables |
|---|---|---|---|
| ESC-50 probing and classification | All 2000 ESC-50 clips, 5-fold CV | Whisper `tiny.en`, `base.en`, `small.en`, `large-v1`; comparison `wav2vec2-base-960h`, `wav2vec2-large-robust-ft-swbd-300h`, `hubert-large-ls960-ft`, `hubert-xlarge` (`hubert-xlarge-ls960-ft`) | `probing_layers.csv`, `heads_esc50.csv`, `per_class_f1.csv` |
| Noise-robust WER | 10 Librispeech `test-clean` clips, clean + 50 ESC-50 noise classes at SNR -10 and +20 dB (500 mixes per SNR) | Whisper models including `large-v1`, plus CTC comparison models: wav2vec2 Base, wav2vec2 robust Large, HuBERT-Large and `hubert-xlarge` | `wer_noise.csv` |

The Librispeech subset uses 10 clips instead of the upstream 40 to fit the
available budget. Mixed audio is generated on the fly from the recorded seed
and manifest; only manifests and result tables are stored in `results/`.

## Repository layout

```text
scripts/
  prepare_data.py          deterministic LibriSpeech clip and ESC-50 mix manifests
  extract_features.py      Whisper encoder features for ESC-50
  extract_features_ssl.py  wav2vec2/HuBERT features for ESC-50
  train_esc50.py           layer-wise probing and TLTR classification heads
  wer_noise.py             clean/noisy WER for Whisper and CTC models
  smoke_test.py            quick check of feature extraction and TLTR forward
results/
  clip_list.csv            10 LibriSpeech test-clean clips and transcripts
  mix_list.csv             1000 mixes (10 clips x 50 noise classes x 2 SNRs)
  probing_layers.csv       per-model/fold/layer probing accuracy and class F1
  heads_esc50.csv          per-model/mode/fold head accuracy and macro F1
  per_class_f1.csv         per-model/mode/fold/class F1 for TLTR heads
  wer_noise.csv            clean, aggregate and per-class WER for all models
  train_esc50_run.json     optional last-run train/probing metadata
  wer_noise_run.json       optional last-run WER metadata
results.ipynb              figures and tables read only from results CSVs
third_party/
  whisper_at/              vendored upstream Whisper-AT source
  whisper-at.patch         minimal patch applied to the vendored copy
THIRD_PARTY.md             upstream provenance and license notes
requirements.txt           Python dependencies
data/                      datasets (ignored by git)
features/                  extracted features and feature run metadata (ignored)
```

## Usage

Install dependencies and place the datasets under `data/`:

- ESC-50 in `data/ESC-50-master/` (`audio/` and `meta/esc50.csv`);
- Librispeech `test-clean` in `data/Librispeech/test-clean/`.

```powershell
pip install -r requirements.txt
python scripts/prepare_data.py --num-clips 10
python scripts/extract_features.py --model tiny.en
python scripts/extract_features.py --model base.en
python scripts/extract_features.py --model small.en
python scripts/extract_features.py --model large-v1 --device cuda
python scripts/extract_features_ssl.py --model wav2vec-base
python scripts/extract_features_ssl.py --model wav2vec-robust-large --device cuda
python scripts/extract_features_ssl.py --model hubert-large --device cuda
python scripts/extract_features_ssl.py --model hubert-xlarge --device cuda
python scripts/train_esc50.py --task probing
python scripts/train_esc50.py --task heads --models tiny.en base.en small.en --modes last_mlp wa_mlp wa_tr_8 lw_tr_1_8 --device cuda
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
On Windows, `train_esc50.py` also accepts `--device directml` for compatible
AMD GPUs. Install `torch-directml` in a Python version supported by that
package (Microsoft's setup currently uses Python 3.10), then run the training
command with `--device directml`. DirectML operator support and performance can
vary; the feature extraction scripts do not accept this device option.

### TLTR modes

The TLTR mode suffix lists attention heads as
`<time_heads>_<layer_heads>`. For `large-v1`, the input feature width is 1280;
other Whisper models use their own `rep_dim`. In intermediate modes,
`time_heads` is reused by each Temporal Transformer. Every Layer Transformer
receives one temporally pooled representation per Whisper encoder layer.

| Mode pattern | Projection and transformer stages |
|---|---|
| `lw_down_tr_<dim>_<time_heads>_<layer_heads>` | Project `rep_dim → dim`; then Temporal and Layer Transformers at `dim`. |
| `lw_double_direct_tr_<dim>_<time_heads>_<layer_heads>` / `lw_triple_direct_tr_<dim>_<time_heads>_<layer_heads>` | Directly project `rep_dim → dim`; then both transformers at `dim`. Use `dim=256` for double-direct or `dim=128` for triple-direct. |
| `lw_double_down_tr_<dim1>_<dim2>_<time_heads>_<layer_heads>` / `lw_triple_down_tr_<dim1>_<dim2>_<dim3>_<time_heads>_<layer_heads>` | Apply the listed projections consecutively before the Temporal Transformer; both transformers use the final dimension. |
| `lw_double_intermediate_tr_<dim1>_<dim2>_<time_heads>_<layer_heads>` | Project to `dim1`, apply a Temporal Transformer, project to `dim2`, then apply a second Temporal Transformer. Pool time before the Layer Transformer. |
| `lw_triple_intermediate_tr_<dim1>_<dim2>_<dim3>_<time_heads>_<layer_heads>` | Project and apply a Temporal Transformer at each listed dimension in sequence; pool time only after the third, then apply the Layer Transformer. |

For example, the intermediate configurations
`lw_double_intermediate_tr_512_256_1_8` and
`lw_triple_intermediate_tr_512_256_128_1_8` use temporal attention with one
head at each width and layer attention with eight heads. The final classifier
maps the selected representation width to the task's `label_dim`.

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
  and `large-v1` for probing and WER, not fine-tuning;
  comparison models `facebook/wav2vec2-base-960h` and
  `facebook/wav2vec2-large-robust-ft-swbd-300h` and
  `facebook/hubert-large-ls960-ft` and `facebook/hubert-xlarge-ls960-ft` for
  CTC WER and ESC-50 probing. SSL model arguments use the aliases
  `wav2vec-base`, `wav2vec-robust-large`, `hubert-large`, and `hubert-xlarge`.
  All models share the same comparison, without size pairing;
  parameter counts are reported in tables when verified.
- WER: 10 Librispeech clips instead of 40, SNR -10 and +20 dB only.
- AudioSet is not reproduced; its numbers are cited from the paper.
