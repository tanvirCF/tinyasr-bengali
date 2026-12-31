# TinyASR Bengali

Fine-tunes the Bengali model of
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), a 34 MiB on-device
speech recognizer, and publishes the result as a new model on Hugging Face.

GitHub Actions runs the flow, Kaggle provides the GPUs and Google Drive keeps a copy of every run:

```mermaid
flowchart LR
    G[GitHub Actions] -- submits a commit --> K[Kaggle, 2 x T4]
    H1[(Hugging Face<br>base model, speech data)] --> K
    K -- weights, scores, logs --> G
    G -- every run --> D[(Google Drive)]
    G -- if better than the original --> H2[(Hugging Face<br>new model)]
```

Kaggle never sees a credential. All tokens stay in GitHub's secrets.

## Run it

1. Connect the accounts once: [docs/setup.md](docs/setup.md).
2. Start the **Fine-tune** workflow, first with the `smoke` configuration, which checks the whole
   path in minutes:

   ```bash
   gh workflow run train.yml -f config=smoke
   ```

3. Start the full run and publish it:

   ```bash
   gh workflow run train.yml -f config=finetune -f publish=true
   ```

A model is only published if its INT4 version has a lower mean word error rate than the original
on the FLEURS and Common Voice test sets.

## What a run does

| Step | Code | Result |
| --- | --- | --- |
| Fetch | `upstream.py` | Base weights and training code at pinned revisions |
| Prepare | `data/` | 16 kHz clips with clean transcripts, no overlap with the test sets |
| Fine-tune | `train.py` | Float32 model, averaged over the last checkpoints |
| Quantize | `train.py`, `export.py` | `bn.tzf.gz` for the TinyASR runtime |
| Evaluate | `recognizer.py`, `evaluate.py` | WER and CER of the original and the new model |
| Package | `package.py` | Model card, weights, scores and logs in one folder |

Settings are in [`configs/`](configs). [docs/training.md](docs/training.md) explains the choices
and the problems in the upstream release that this code works around.

## Development

```bash
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev]" jiwer soundfile soxr numpy safetensors
uv run --no-sync pytest
```

With an NVIDIA GPU, the pipeline also runs without Kaggle:

```bash
bash scripts/setup_gpu.sh .venv
.venv/bin/tinyasr-bn run --config configs/smoke.yaml
```

## License

Apache 2.0, like TinyASR. The training data is FLEURS (CC BY 4.0) and Common Voice (CC0).
