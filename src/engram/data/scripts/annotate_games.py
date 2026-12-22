import math
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import chess
import polars as pl
import typer
from rich.console import Console
from rich.progress import Progress

CONVERT_BLOCK_SIZE = 3_000
JOINT_BLOCK_SIZE = 30_000

os.environ["POLARS_MAX_THREADS"] = "1"
err_output = Console(stderr=True)


def annotate(
    min_elo: Annotated[int, typer.Option(min=1, help="Minimum elo required to select a game")] = 2000,
    min_full_moves: Annotated[int, typer.Option(min=1, help="Minimum number of moves to select a game")] = 30,
    data_dir: Annotated[Path, typer.Option(file_okay=False, help="Repisitory to download datasets")] = Path(
        "data"
    ),
) -> None:
    output_dir = _create_output_directory(data_dir, min_elo, min_full_moves)
    filename_to_games = _load_games(_find_selected_games_path(data_dir, min_elo, min_full_moves))
    evaluations = _load_evaluations(_find_evalations_path(data_dir))

    with Progress(console=err_output) as progress:
        task = progress.add_task("Annotating...", total=len(filename_to_games))

        for filename, games in filename_to_games.items():
            output_path = output_dir / filename
            if _is_file_already_annotated(output_path):
                continue

            parts_dir = output_dir / f"{output_path.stem}.parts"
            _annotate_file(games, evaluations, parts_dir)

            tmp_path = output_path.with_name(f"{output_path.name}.tmp")
            pl.scan_parquet(parts_dir / "part-*.parquet").sink_parquet(tmp_path)
            tmp_path.replace(output_path)
            shutil.rmtree(parts_dir)
            progress.advance(task, advance=1)


def _is_file_already_annotated(output_path: Path) -> bool:
    return output_path.exists()


def _create_output_directory(data_dir: Path, min_elo: int, min_full_moves: int) -> Path:
    folder_name = f"{min_elo}elo-{min_full_moves}m"
    folder_path = data_dir / "annotated" / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path


def _find_selected_games_path(data_dir: Path, min_elo: int, min_full_moves: int) -> Path:
    folder_name = f"{min_elo}elo-{min_full_moves}m"
    folder_path = data_dir / "selected" / folder_name

    if not folder_path.exists():
        raise ValueError(f"The configuration {min_elo} elo and {min_full_moves} moves could not be found")

    return folder_path


def _find_evalations_path(data_dir: Path):
    folder_path = data_dir / "evaluations"
    if not folder_path.exists():
        raise ValueError("The evaluations could not be found")

    return folder_path


def _load_games(dir: Path) -> dict[str, pl.LazyFrame]:
    filepaths = list(dir.glob("**/*.parquet"))
    filenames = [filepath.name for filepath in filepaths]
    return {
        filename: pl.scan_parquet(filepath) for filename, filepath in zip(filenames, filepaths, strict=True)
    }


def _load_evaluations(dir: Path) -> pl.LazyFrame:
    return pl.scan_parquet(dir / "**/*.parquet")


def _annotate_file(games: pl.LazyFrame, evaluations: pl.LazyFrame, parts_dir: Path) -> None:
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_rows = games.select(pl.len()).collect().item()
    n_blocks = math.ceil(n_rows / JOINT_BLOCK_SIZE)

    for block_idx in range(n_blocks):
        part_path = parts_dir / f"part-{block_idx:05d}.parquet"
        if part_path.exists():
            continue

        converted_file = _convert_games_to_uci_fen(
            games.slice(block_idx * JOINT_BLOCK_SIZE, JOINT_BLOCK_SIZE)
        )
        annotated_block = (
            _annotate_games(converted_file, evaluations)
            .select(["moves", "targets"])
            .collect(engine="streaming")
        )

        part_tmp = part_path.with_name(f"{part_path.name}.tmp")
        annotated_block.write_parquet(part_tmp)
        part_tmp.replace(part_path)
        print(f"Bloc {block_idx + 1}/{n_blocks} annotated")


def _convert_games_to_uci_fen(games: pl.LazyFrame) -> pl.LazyFrame:
    n_rows = games.select(pl.len()).collect().item()
    converted_blocks: list[pl.DataFrame] = []

    with ProcessPoolExecutor(max_workers=10, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(
                _convert_block_to_uci_fen, games.slice(block_idx * CONVERT_BLOCK_SIZE, CONVERT_BLOCK_SIZE)
            )
            for block_idx in range(math.ceil(n_rows / CONVERT_BLOCK_SIZE))
        ]

        for future in as_completed(futures):
            try:
                converted_block = future.result()
            except Exception as error:
                pool.shutdown(cancel_futures=True)
                raise error

            converted_blocks.append(converted_block)
            print(f"{len(converted_blocks) * CONVERT_BLOCK_SIZE} / {n_rows} Converted")

    return pl.concat(converted_blocks).lazy()


def _convert_block_to_uci_fen(block: pl.LazyFrame) -> pl.DataFrame:
    return (
        block.with_columns(
            pl.col("moves")
            .map_elements(
                _san_to_uci_fen,
                return_dtype=pl.Struct({"moves_uci": pl.List(pl.String), "fen": pl.List(pl.String)}),
            )
            .alias("_parsed")
        )
        .unnest("_parsed")
        .select(["moves_uci", "fen"])
        .collect(engine="streaming")
    )


def _san_to_uci_fen(game_san: pl.Series) -> tuple[pl.Series, pl.Series]:
    board = chess.Board()
    uci: list[str] = []
    fen: list[str] = [board.epd()]

    for ply in game_san:
        move = board.push_san(ply)
        uci.append(move.uci())
        fen.append(board.epd())

    fen.pop()

    return pl.Series(uci), pl.Series(fen)


def _annotate_games(uci_fen_games: pl.LazyFrame, evaluations: pl.LazyFrame) -> pl.LazyFrame:
    indexed_moves = (
        uci_fen_games.with_row_index("game_idx").explode(["moves_uci", "fen"]).with_row_index("move_idx")
    )

    fen_to_evaluate = evaluations.join(indexed_moves.select("fen").unique(), on="fen", how="semi")

    evaluated_moves = indexed_moves.join(fen_to_evaluate, on="fen", how="left")

    return evaluated_moves.group_by("game_idx").agg(
        pl.col("moves_uci").sort_by("move_idx").alias("moves"),
        pl.col("move").sort_by("move_idx").alias("targets"),
    )
