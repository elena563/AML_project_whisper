Code from https://github.com/YuanGongND/whisper-at, commit 17d94d6, license BSD-2

## Changes from upstream

Baseline: commit `17d94d6acd53866390ce70f95afa13507dcb8aef`. The full diff against
that commit is in `third_party/whisper-at.patch`.

The changes touch imports only; no logic changes. Paths below are relative to
`third_party/whisper_at/`.

| File | Line | Change | Reason |
|---|---|---|---|
| `src/whisper_at_train/run.py` | 20, 22, 23 | `dataloader_feat`, `traintest`, and `models` imports made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/whisper_at_train/traintest.py` | 12 | `utilities` import made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/whisper_at_train/utilities/compute_mAP.py` | 10 | `stats` import made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/noise_robust_asr/intermediate_feat_extract/whisper_feat_extracrt/tests/test_audio.py` | 5 | `whisper.audio` import made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/noise_robust_asr/intermediate_feat_extract/whisper_feat_extracrt/tests/test_normalizer.py` | 3, 4 | `whisper.normalizers` imports made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/noise_robust_asr/intermediate_feat_extract/whisper_feat_extracrt/tests/test_tokenizer.py` | 1 | `whisper.tokenizer` import made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |
| `src/noise_robust_asr/intermediate_feat_extract/whisper_feat_extracrt/tests/test_transcribe.py` | 6 | `whisper` import made absolute with `AML_project_whisper.third_party...` | Adapt imports to the repository layout |

The BSD-2 license and original copyright notice stay in
`third_party/whisper_at/LICENSE`.
