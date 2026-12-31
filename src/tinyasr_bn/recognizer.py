"""Greedy full-context recognition with the upstream PyTorch model.

Upstream publishes its trainer but no PyTorch decoder, so scoring needs one. It covers the
Bengali pack: a single language, whose vocabulary needs no language mask.
"""

from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch import Tensor, nn

from .checkpoints import load_state
from .config import LANG
from .paths import Workspace

BLANK = 0
END_OF_UTTERANCE = 12
#: Log-mel value of silence, which lhotse also uses to pad training batches.
LOG_EPSILON = -23.025850929940457
#: Upper bound on tokens emitted without advancing in time, against endless loops.
MAX_TOKENS_PER_FRAME = 10


def _import_upstream(workspace: Workspace):
    """Import the upstream recipe, which expects to be configured through the environment."""
    support = workspace.train_code / "support"
    os.environ.update(
        TRAINING_ROOT=str(support),
        V5_LANGS=LANG,
        V5_OWN_PIECES=LANG,
        V5_TOK_SIZE="1024",
        V5_TOK_ALIAS="",
        V5_BPE_DROPOUT="0",
    )
    for path in (support, workspace.icefall, workspace.train_code / "zapformer_v10"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import train as recipe
    from v5tok import Tokenizer

    return recipe, Tokenizer


class Recognizer:
    """A TinyASR Bengali checkpoint, ready to transcribe batches of audio."""

    def __init__(self, workspace: Workspace, checkpoint: Path, device: str) -> None:
        from lhotse import Fbank, FbankConfig

        recipe, tokenizer_class = _import_upstream(workspace)
        self.device = torch.device(device)
        self.tokenizer = tokenizer_class(str(workspace.tokenizer))
        self.features = Fbank(FbankConfig(num_mel_bins=80))
        self.model = self._build(recipe, workspace)
        self._load(checkpoint)
        self.model.to(self.device).eval()
        self.language = torch.zeros(1, dtype=torch.long, device=self.device)

    def _build(self, recipe, workspace: Workspace) -> nn.Module:
        spec = json.loads((workspace.train_code / "recipes/zapformer_c6.json").read_text())
        parser: ArgumentParser = recipe.get_parser()
        recipe.LibriSpeechAsrDataModule.add_arguments(parser)
        arguments = [part for k, v in spec["args"].items() for part in (f"--{k}", str(v))]
        params = recipe.get_params()
        params.update(vars(parser.parse_args(arguments)))
        params.update(
            vocab_size=self.tokenizer.vocab_size,
            blank_id=BLANK,
            sos_id=1,
            eos_id=1,
            # Full context: the accurate second pass of the runtime.
            chunk_size="-1",
            left_context_frames="-1",
        )
        model = recipe.get_model(params)
        # The trainer attaches these after get_model().
        model.use_zapformer = True
        model.lang_embed = nn.Embedding(16, int(params.encoder_dim.split(",")[0]))
        model.lang_dec = nn.Embedding(16, params.decoder_dim)
        self.durations = [int(d) for d in params.tdt_durations.split(",")]
        return model

    def _load(self, checkpoint: Path) -> None:
        result = self.model.load_state_dict(load_state(checkpoint), strict=False)
        # The simple_* heads only serve the training loss, so runtime files omit them.
        missing = [k for k in result.missing_keys if not k.startswith("simple_")]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"{checkpoint} does not fit the model: missing {missing}, "
                f"unexpected {result.unexpected_keys}"
            )

    @torch.inference_mode()
    def transcribe(self, audio: list[Tensor]) -> list[str]:
        """Transcribe 16 kHz mono waveforms, each a 1-D float tensor."""
        features = [self.features.extract(samples, 16_000) for samples in audio]
        features = [torch.as_tensor(f) for f in features]
        lengths = torch.tensor([len(f) for f in features], device=self.device)
        padded = nn.utils.rnn.pad_sequence(features, batch_first=True, padding_value=LOG_EPSILON)
        self.model._v5_lang = self.language.expand(len(audio))
        encoded, encoded_lengths = self.model.forward_encoder(padded.to(self.device), lengths)
        return [self.tokenizer.decode(t) for t in self._search(encoded, encoded_lengths)]

    def _predict(self, history: Tensor) -> Tensor:
        out = self.model.decoder(history, need_pad=False)[:, 0]
        return self.model.joiner.decoder_proj(out + self.model.lang_dec(self.language))

    def _search(self, encoded: Tensor, lengths: Tensor) -> list[list[int]]:
        """Greedy TDT search: each step predicts a token and how many frames to skip."""
        joiner = self.model.joiner
        batch = len(encoded)
        rows = torch.arange(batch, device=self.device)
        durations = torch.tensor(self.durations, device=self.device)
        frames = joiner.encoder_proj(encoded)
        # Negative ids embed to zero, which is how training pads the left context.
        history = torch.full((batch, self.model.decoder.context_size), -1, device=self.device)
        history[:, -1] = BLANK
        predicted = self._predict(history)
        time = torch.zeros(batch, dtype=torch.long, device=self.device)
        stalled = torch.zeros_like(time)
        steps = []
        while (active := time < lengths).any():
            hidden = torch.tanh(frames[rows, time.clamp(max=frames.shape[1] - 1)] + predicted)
            token = joiner.output_linear(hidden).argmax(-1)
            skip = durations[joiner.duration_linear(hidden).argmax(-1)]
            emit = active & (token != BLANK)
            stalled = torch.where(emit & (skip == 0), stalled + 1, 0)
            # A blank, or too many tokens on one frame, must move forward.
            forced = ~emit | (stalled >= MAX_TOKENS_PER_FRAME)
            skip = torch.where(forced, skip.clamp(min=1), skip)
            steps.append(torch.where(emit, token, BLANK))
            shifted = torch.cat([history[:, 1:], token[:, None]], dim=1)
            history = torch.where(emit[:, None], shifted, history)
            predicted = self._predict(history)
            time = time + skip * active
        if not steps:
            return [[] for _ in range(batch)]
        return [
            [t for t in row if t not in (BLANK, END_OF_UTTERANCE)]
            for row in torch.stack(steps, 1).tolist()
        ]
