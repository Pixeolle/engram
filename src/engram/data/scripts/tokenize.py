import json
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import polars as pl
import typer

from engram.chess.tokenizer.square_tokenizer import SquareTokenizer
from engram.data.tokenized import METADATA_FILENAME, TokenizedMetadata
from engram.data.tokenizer.base import Tokenizer

TOKENS_DTYPE = np.dtype(np.uint8)
TOKEN_FILES = ("moves", "targets")


class AvailableTokenizer(StrEnum):
    tokenizer_cls: type[Tokenizer]

    def __new__(cls, tokenizer_cls: type[Tokenizer]) -> "AvailableTokenizer":
        tokenizer_name = str.__new__(cls, tokenizer_cls.name())
        tokenizer_name._value_ = tokenizer_cls.name()
        tokenizer_name.tokenizer_cls = tokenizer_cls
        return tokenizer_name

    SQUARE = SquareTokenizer


def tokenize(
    tokenizer_choice: Annotated[AvailableTokenizer, typer.Argument(help="Tokenizer to use")],
    min_elo: Annotated[int, typer.Option(min=1, help="Minimum elo required to select a game")] = 2000,
    min_full_moves: Annotated[int, typer.Option(min=1, help="Minimum number of moves to select a game")] = 30,
    data_dir: Annotated[Path, typer.Option(file_okay=False, help="Directory of the datasets")] = Path("data"),
) -> None:
    output_dir = _create_output_dir(data_dir, tokenizer_choice, min_elo, min_full_moves)
    if _is_already_tokenized(output_dir):
        print(f"Already tokenized : {output_dir.as_posix()}")
        return

    month_paths = _list_annotated_months(data_dir, min_elo, min_full_moves)
    tokenizer = tokenizer_choice.tokenizer_cls()
    missing_target_id = tokenizer.vocab_size

    lengths = _write_tokens(month_paths, tokenizer, missing_target_id, output_dir)
    _write_npy_atomically(output_dir / "lengths.npy", lengths)

    metadata = TokenizedMetadata(
        tokenizer_name=tokenizer.name(),
        vocab_size=tokenizer.vocab_size,
        missing_target_id=missing_target_id,
        tokens_dtype=TOKENS_DTYPE.name,
        num_games=len(lengths),
        num_tokens=int(lengths.sum(dtype=np.int64)),
        min_elo=min_elo,
        min_full_moves=min_full_moves,
    )
    _check_file_sizes(output_dir, metadata)
    _write_json_atomically(output_dir / METADATA_FILENAME, asdict(metadata))

    print(f"{metadata.num_games} games and {metadata.num_tokens} tokens wrote in {output_dir.as_posix()}")


def _create_output_dir(data_dir: Path, tokenizer_name: str, min_elo: int, min_full_moves: int) -> Path:
    folder_path = data_dir / "tokenized" / tokenizer_name / f"{min_elo}elo-{min_full_moves}m"
    folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path


def _is_already_tokenized(output_dir: Path) -> bool:
    return (output_dir / METADATA_FILENAME).exists()


def _list_annotated_months(data_dir: Path, min_elo: int, min_full_moves: int) -> list[Path]:
    folder_path = data_dir / "annotated" / f"{min_elo}elo-{min_full_moves}m"
    month_paths = sorted(folder_path.glob("*.parquet"))

    if not month_paths:
        raise ValueError(f"Could not found annotated games in {folder_path.as_posix()}")

    return month_paths


def _write_tokens(
    month_paths: list[Path], tokenizer: Tokenizer, missing_target_id: int, output_dir: Path
) -> np.ndarray:
    tmp_paths = {name: output_dir / f"{name}.bin.tmp" for name in TOKEN_FILES}
    lengths_per_month: list[np.ndarray] = []

    with tmp_paths["moves"].open("wb") as moves_file, tmp_paths["targets"].open("wb") as targets_file:
        for month_path in month_paths:
            games = _tokenize_month(month_path, tokenizer, missing_target_id)

            _to_tokens_array(games["moves"]).tofile(moves_file)
            _to_tokens_array(games["targets"]).tofile(targets_file)
            lengths_per_month.append(games["lengths"].to_numpy())

            print(f"{month_path.name} : {games.height} games tokenized")

    for name, tmp_path in tmp_paths.items():
        tmp_path.replace(output_dir / f"{name}.bin")

    return np.concatenate(lengths_per_month)


def _tokenize_month(month_path: Path, tokenizer: Tokenizer, missing_target_id: int) -> pl.DataFrame:
    games = (
        pl.scan_parquet(month_path)
        .pipe(_tokenize_columns, tokenizer)
        .pipe(_fill_missing_targets, missing_target_id)
        .pipe(_add_lengths)
        .collect(engine="streaming")
    )
    _check_alignment(games)
    return games


def _tokenize_columns(games: pl.LazyFrame, tokenizer: Tokenizer) -> pl.LazyFrame:
    return games.select(
        tokenizer.encode_expr(pl.col("moves")),
        tokenizer.encode_expr(pl.col("targets")),
    )


def _fill_missing_targets(games: pl.LazyFrame, missing_target_id: int) -> pl.LazyFrame:
    return games.with_columns(pl.col("targets").list.eval(pl.element().fill_null(missing_target_id)))


def _add_lengths(games: pl.LazyFrame) -> pl.LazyFrame:
    return games.with_columns(pl.col("moves").list.len().cast(pl.UInt16).alias("lengths"))


def _check_alignment(games: pl.DataFrame) -> None:
    lengths = games["lengths"]
    if (lengths != games["moves"].list.len()).any() or (lengths != games["targets"].list.len()).any():
        raise ValueError("Moves and targets do not have the same number of tokens")


def _to_tokens_array(column: pl.Series) -> np.ndarray:
    return column.explode().to_numpy().astype(TOKENS_DTYPE, copy=False)


def _check_file_sizes(output_dir: Path, metadata: TokenizedMetadata) -> None:
    expected_bytes = metadata.num_tokens * TOKENS_DTYPE.itemsize
    for name in TOKEN_FILES:
        actual_bytes = (output_dir / f"{name}.bin").stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"{name}.bin : {actual_bytes} bytes instead of {expected_bytes}")


def _write_npy_atomically(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("wb") as file:
        np.save(file, array)
    tmp_path.replace(path)


def _write_json_atomically(path: Path, content: dict[str, Any]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(content, indent=2))
    tmp_path.replace(path)
