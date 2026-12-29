import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

METADATA_FILENAME = "metadata.json"
MOVES_FILENAME = "moves.bin"
TARGETS_FILENAME = "targets.bin"
LENGTHS_FILENAME = "lengths.npy"
TOKEN_FILENAMES = (MOVES_FILENAME, TARGETS_FILENAME)

TOKENS_DTYPE = np.dtype(np.uint8)


@dataclass(frozen=True)
class TokenizedMetadata:
    tokenizer_name: str
    vocab_size: int
    missing_target_id: int
    tokens_dtype: str
    num_games: int
    num_tokens: int
    min_elo: int
    min_full_moves: int

    @classmethod
    def load(cls, dataset_dir: Path) -> "TokenizedMetadata":
        path = dataset_dir / METADATA_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"{path.as_posix()} not found: tokenization is missing or incomplete")
        return cls(**json.loads(path.read_text()))


def check_dataset_files(dataset_dir: Path, metadata: TokenizedMetadata, lengths: np.ndarray) -> None:
    expected_bytes = metadata.num_tokens * np.dtype(metadata.tokens_dtype).itemsize
    for filename in TOKEN_FILENAMES:
        actual_bytes = (dataset_dir / filename).stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"{filename}: {actual_bytes} bytes instead of {expected_bytes}")

    if len(lengths) != metadata.num_games or int(lengths.sum()) != metadata.num_tokens:
        raise ValueError(f"{LENGTHS_FILENAME} does not match {METADATA_FILENAME}")
