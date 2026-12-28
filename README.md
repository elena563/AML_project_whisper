# Whisper-AT

## Advanced Machine Learning Project 2026/27

by Elena Zen and Matteo Cervini

## Feature extraction

`scripts/extract_features.py` extracts all Whisper encoder layer
representations for every ESC-50 WAV clip. Each clip yields a
`[n_layer, 25, rep_dim]` tensor in `float16`, stored in one `features.npy`
memmap. `progress.npy` tracks completed clips, `manifest.csv` maps audio files
to indices, and `run.json` records model, inputs, and shape, so rerunning with
the same configuration resumes an interrupted job. The default output folder is
`features/esc50/<model>`.

The extraction recipe follows the two upstream scripts in
`third_party/whisper_at/src/noise_robust_asr/intermediate_feat_extract/`
(`esc-50/extract_esc50_whisper_all_pool.py` and
`as_full/extract_as_full_whisper_all.py`): same patched Whisper fork with
`transcribe_audio`, same 10-second window (pad/trim to 1000 mel frames), same
drop of the initial representation (`[1:]`), and same mean `block_reduce`.
The upstream scripts are vendored under `third_party/` but kept separate from
our scripts because the authors wrote them for their cluster:

- hardcoded `/data/sls/scratch/yuangong/whisper-a/...` paths, checkpoints
  included;
- JSON split input (`esc_train_data_1.json`, `esc_eval_data_1.json`), while we
  use the official `audio/` folder and `meta/esc50.csv`;
- one compressed `.npz` per clip (2000 files), with no fp16, no manifest, and
  no resume;
- ESC-50 pooling 10 gives 50 time steps, while TLTR reads 25, so we pool by 20
  as the AudioSet script does;
- audio loads through the `ffmpeg` binary, while our script uses `soundfile`
  and `scipy.signal.resample_poly`.

## Smoke test

`scripts/smoke_test.py` checks the whole chain on CPU in a few minutes. It
loads the Whisper fork with the `tiny.en` model (or a compatible `.pt` file passed
with `--checkpoint`), extracts features from the first `--num-clips` clips,
checks that `n_layer` and `rep_dim` match `model.dims`, and runs a `TLTR`
forward pass on a random `[2, n_layer, time_steps, rep_dim]` input. When it
finds no WAV in the given folder, it falls back to a synthetic zero clip of
`--synthetic-seconds` seconds.

```powershell
python scripts/smoke_test.py --model tiny.en --num-clips 5 --data-dir data/ESC-50-master/audio
```

Defaults: `--pool-factor 20`, `--label-dim 50`, `--reduced-dim 512`,
`--time-heads 1`, `--layer-heads 8`. The script prints the feature shape,
source seconds, mel window duration, and TLTR input/output shapes.

## Differences from the paper

The paper uses `large-v1`, `medium.en`, `small.en`, `base.en`, and `tiny.en`.
This reproduction uses `tiny.en`, `base.en`, and `small.en`. Whisper-Large is
covered only if the extraction feasibility test succeeds, so its comparison
numbers are not reproduced.

The comparison models follow the upstream scripts: `facebook/wav2vec2-base-960h`
and `facebook/wav2vec2-large-robust-ft-swbd-300h` (plus parameter counts in the
results table). All models share the same comparison without size pairing.