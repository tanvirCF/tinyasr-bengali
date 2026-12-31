# Training notes

## Data

| Corpus | Used for training | Share of batches |
| --- | --- | ---: |
| FLEURS `bn_in` | train split | 25% |
| Common Voice 17.0 `bn` | train split, and two shards of clips awaiting review | 75% |

- Clips that share a sentence or a speaker with a development or test clip are dropped.
- Both corpora have punctuation, which the model is meant to produce. OpenSLR 53, the largest open
  Bengali corpus, has none and would teach the model to leave it out.
- TinyASR uses the straight double quote as its end-of-utterance token. Quotation marks are
  therefore written as « and » in the labels.
- The trainer silently drops clips with characters the tokenizer lacks. Normalization
  (`data/text.py`) maps the common ones, such as curly quotes, to known characters.

## Settings

- The learning rate, step offset and QAT schedule follow the upstream fine-tuning scripts.
- `max_duration` is seconds of audio per GPU and step. 300 is meant for the 16 GB of a T4; raise it
  on larger cards.
- T4 GPUs have no native bf16, so training uses fp16. Set `precision: bf16` on newer cards.

## Evaluation

Upstream has no PyTorch decoder, so `recognizer.py` implements greedy TDT search with full context.
The INT4 rows score the exported file itself, expanded back to float32, not the checkpoint it was
made from. On 41 FLEURS development clips the original model reaches 14.4% WER this way; upstream
reports 14.4% on the test set.

## Problems in the pinned upstream release

| Problem | Handled in |
| --- | --- |
| The tokenizer is stored as `tok_bn`, the trainer looks for `bn` | `upstream.py` |
| The exporter imports `load_model_state`, which is missing ([discussion](https://huggingface.co/TelegramMessenger/TinyASR/discussions/1)) | `export.py` |
| `checkpoint.py` cannot read the trainer's own checkpoints | `checkpoints.py` |
| `qat_and_export.sh` cannot set the batch size, whose default needs a large GPU | `train.py` |
| Lhotse 2.0 removed the sampler checkpoints that the trainer writes | `pyproject.toml` |
