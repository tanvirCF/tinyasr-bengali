"""Download Bengali FLEURS and Common Voice and turn them into clip lists."""

from __future__ import annotations

import csv
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..config import LANG, CommonVoiceConfig, DataConfig, FleursConfig
from .audio import extract_clips
from .text import normalize_label


@dataclass(frozen=True)
class Clip:
    """One utterance before its audio has been extracted."""

    stem: str
    text: str
    speaker: str = ""


@dataclass(frozen=True)
class Utterance:
    """One utterance on disk."""

    id: str
    audio: Path
    text: str
    seconds: float

    def to_json(self) -> dict[str, str]:
        return {"id": self.id, "audio": str(self.audio), "text": self.text}


@dataclass(frozen=True)
class Corpus:
    name: str
    weight: float
    train: list[Utterance]
    dev: list[Utterance]
    test: list[Utterance]


def _sample(clips: list[Clip], limit: int | None, seed: int) -> list[Clip]:
    if limit is None or len(clips) <= limit:
        return clips
    return random.Random(seed).sample(clips, limit)


def exclude_overlap(clips: Iterable[Clip], held_out: Iterable[Clip]) -> list[Clip]:
    """Drop training clips that share a sentence or a speaker with held-out clips."""
    texts, speakers = set(), set()
    for clip in held_out:
        texts.add(clip.text)
        if clip.speaker:
            speakers.add(clip.speaker)
    return [c for c in clips if c.text not in texts and c.speaker not in speakers]


def _extract(
    corpus: str, clips: list[Clip], archives: Iterable[Path], audio_dir: Path, data: DataConfig
) -> list[Utterance]:
    by_stem = {clip.stem: clip for clip in clips}
    utterances = []
    for archive in archives:
        for stem, seconds in extract_clips(archive, by_stem.keys(), audio_dir):
            if data.min_seconds <= seconds <= data.max_seconds:
                path = audio_dir / f"{stem}.flac"
                utterances.append(Utterance(f"{corpus}-{stem}", path, by_stem[stem].text, seconds))
    return utterances


def read_fleurs_tsv(path: Path) -> list[Clip]:
    """The columns are id, file name, raw transcript, and four that are not needed here."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [Clip(Path(row[1]).stem, normalize_label(row[2])) for row in rows]


def read_common_voice_tsv(path: Path) -> list[Clip]:
    """Skip clips that more listeners rejected than accepted."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [
            Clip(Path(row["path"]).stem, normalize_label(row["sentence"]), row["client_id"])
            for row in rows
            if int(row["up_votes"]) >= int(row["down_votes"])
        ]


def _load_split(
    corpus: str,
    clips: dict[str, list[Clip]],
    archives: dict[str, list[Path]],
    weight: float,
    data: DataConfig,
    audio_dir: Path,
) -> Corpus:
    splits = {
        split: _extract(corpus, clips[split], archives[split], audio_dir / corpus / split, data)
        for split in ("train", "dev", "test")
    }
    if empty := [split for split, utterances in splits.items() if not utterances]:
        raise RuntimeError(f"{corpus}: no usable clips in {empty}")
    return Corpus(corpus, weight, **splits)


def load_fleurs(config: FleursConfig, data: DataConfig, audio_dir: Path, seed: int) -> Corpus:
    def fetch(name: str) -> Path:
        return Path(
            hf_hub_download(
                config.repo,
                f"data/{LANG}_in/{name}",
                repo_type="dataset",
                revision=config.revision,
            )
        )

    clips = {split: read_fleurs_tsv(fetch(f"{split}.tsv")) for split in ("train", "dev", "test")}
    clips["train"] = exclude_overlap(clips["train"], clips["dev"] + clips["test"])
    limits = {
        "train": config.max_train_clips,
        "dev": data.dev_clips_per_corpus,
        "test": data.test_clips_per_corpus,
    }
    clips = {split: _sample(clips[split], limits[split], seed) for split in clips}
    archives = {split: [fetch(f"audio/{split}.tar.gz")] for split in clips}
    return _load_split("fleurs", clips, archives, config.weight, data, audio_dir)


def load_common_voice(
    config: CommonVoiceConfig, data: DataConfig, audio_dir: Path, seed: int
) -> Corpus:
    def fetch(name: str) -> Path:
        return Path(
            hf_hub_download(config.repo, name, repo_type="dataset", revision=config.revision)
        )

    def transcripts(split: str) -> list[Clip]:
        return read_common_voice_tsv(fetch(f"transcript/{LANG}/{split}.tsv"))

    def shard(split: str, index: int) -> Path:
        return fetch(f"audio/{LANG}/{split}/{LANG}_{split}_{index}.tar")

    clips = {split: transcripts(split) for split in ("train", "dev", "test")}
    archives = {split: [shard(split, 0)] for split in clips}
    held_out = clips["dev"] + clips["test"]
    if config.other_shards:
        clips["train"] += transcripts("other")
        archives["train"] += [shard("other", index) for index in config.other_shards]
    clips["train"] = exclude_overlap(clips["train"], held_out)
    limits = {
        "train": config.max_train_clips,
        "dev": data.dev_clips_per_corpus,
        "test": data.test_clips_per_corpus,
    }
    clips = {split: _sample(clips[split], limits[split], seed) for split in clips}
    return _load_split("common_voice", clips, archives, config.weight, data, audio_dir)
