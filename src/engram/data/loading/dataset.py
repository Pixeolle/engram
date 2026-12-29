import json
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Int
from torch import Tensor
from torch.utils.data import Dataset

from engram.data.scripts.tokenize import AvailableTokenizer
from engram.data.tokenized import (
    LENGTHS_FILENAME,
    METADATA_FILENAME,
    MOVES_FILENAME,
    TokenizedMetadata,
    check_dataset_files,
)


class TrainingPhase(StrEnum):
    MAIN = "main"
    POST = "post"


class ChessDataset(Dataset):
    def __init__(self, dataset_dir: Path, training_phase: TrainingPhase) -> None:
        self.dataset_dir = dataset_dir
        self.training_phase = training_phase
        self.metadata = _load_metadata(dataset_dir)
        lengths = np.load(dataset_dir / LENGTHS_FILENAME)
        check_dataset_files(dataset_dir, self.metadata, lengths)

        tokenizer = AvailableTokenizer(self.metadata.tokenizer_name).tokenizer_cls()
        dtype = np.dtype(self.metadata.tokens_dtype)
        self.start_token = np.array([tokenizer.start_id], dtype=dtype)
        self.end_token = np.array([tokenizer.end_id], dtype=dtype)
        self.offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        self._moves: np.memmap | None = None

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> tuple[Int[Tensor, " seq"], Int[Tensor, " seq"]]:
        if self._moves is None:
            self._moves = self._open(MOVES_FILENAME)

        start, stop = self.offsets[index], self.offsets[index + 1]
        game = np.concat([self.start_token, self._moves[start:stop], self.end_token])
        tokens = torch.from_numpy(game)

        return tokens[:-1], tokens[1:]

    def _open(self, filename: str) -> np.memmap:
        return np.memmap(self.dataset_dir / filename, dtype=self.metadata.tokens_dtype, mode="readonly")


def _load_metadata(data_dir: Path) -> TokenizedMetadata:
    metadata_path = data_dir / METADATA_FILENAME

    with metadata_path.open("rb") as file:
        return TokenizedMetadata(**json.load(file))
