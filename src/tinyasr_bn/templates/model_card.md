---
license: apache-2.0
language:
- bn
library_name: tinyasr
pipeline_tag: automatic-speech-recognition
base_model: TelegramMessenger/TinyASR
base_model_relation: finetune
datasets:
- google/fleurs
- fsicoli/common_voice_17_0
metrics:
- wer
- cer
tags:
- tinyasr
- zapformer
- on-device
- int4
---

# TinyASR Bengali

[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)'s Bengali speech
recognition model, fine-tuned on FLEURS and Common Voice. It has the same size, format and
architecture as the original, so it can replace `bn.tzf.gz` in any TinyASR application.

## Results

WER / CER in percent, lower is better. All four models were scored by the same decoder.

$results

Tested on every usable clip of the test splits ($fleurs_clips and $common_voice_clips clips), with
full-context greedy decoding. Punctuation and case are ignored. TinyASR's own benchmark uses a
different decoder and text normalization, so compare rows of this table with each other.

## Files

| Path | Use |
| --- | --- |
| `models/bn.tzf.gz` | INT4 model for the [TinyASR runtime](https://github.com/dkaraush/tinyasr) |
| `checkpoints/float32/bn/` | float32 weights and tokenizer, for further fine-tuning |
| `run.json` | Exact configuration, data hours and scores of the run |

## Training

| | |
| --- | --- |
| Speech | $fleurs_hours h FLEURS ($fleurs_share% of batches), $common_voice_hours h Common Voice ($common_voice_share%) |
| Fine-tuning | $steps steps in float32, last checkpoints averaged |
| Quantization | $qat_steps steps of quantization-aware training, then INT4 export |
| Base revision | `$base_revision` |
| Code | [$source]($source) at `$commit` |

Clips that share a sentence or a speaker with a development or test clip were removed from the
training data.

## Limitations

- Training speech is mostly read aloud. Spontaneous, noisy or strongly dialectal speech is not
  covered by these results.
- Part of the Common Voice training clips were not yet reviewed by its community.
- TinyASR's original training data is not public in detail, so overlap between it and these test
  sets cannot be ruled out, for the original or for this model.

## Licenses

The model is released under Apache 2.0, like TinyASR. Training data:
[FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) and
[Common Voice](https://commonvoice.mozilla.org) (CC0).
