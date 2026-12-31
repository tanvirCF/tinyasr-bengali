"""Bengali transcript normalization for training labels and for scoring."""

from __future__ import annotations

import re
import unicodedata

# Characters missing from the tokenizer become <unk>, and the trainer silently drops clips whose
# transcript contains <unk>. These have an equivalent the tokenizer knows.
_LABEL_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": ",",
        "\u201c": "«",
        "\u201d": "»",
        "\u2013": "—",
        "[": "(",
        "]": ")",
        "\u09f7": "।",  # currency numerator, used as a look-alike danda
        "|": "।",
        "\u00a0": " ",
        "\u200b": None,
        "\ufeff": None,
    }
)
_OPENING_QUOTE = re.compile(r'(?:(?<=[\s(—-])|^)"(?=\S)')
_ZERO_WIDTH = re.compile("[\u200b-\u200d\u2060\ufeff]")
_SPACES = re.compile(r"\s+")


def normalize_label(text: str) -> str:
    """Clean a transcript for training; punctuation is part of what the model learns.

    TinyASR reads a straight double quote as its end-of-utterance token, so quotation marks
    must be written as « and ».
    """
    text = unicodedata.normalize("NFC", text).translate(_LABEL_MAP)
    text = _OPENING_QUOTE.sub("«", text).replace('"', "»")
    return _SPACES.sub(" ", text).strip()


def normalize_for_scoring(text: str) -> str:
    """Reduce text to words, so WER and CER ignore punctuation, case and invisible characters."""
    text = _ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text)).casefold()
    # Marks (M) are kept: they carry Bengali vowel signs and conjuncts.
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return _SPACES.sub(" ", "".join(kept)).strip()
