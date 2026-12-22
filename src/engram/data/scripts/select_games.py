import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from rich.console import Console
from rich.progress import Progress, TaskID

HF_GAMES_DATASET = "Lichess/standard-chess-games"


err_output = Console(stderr=True)


def select(
    million_full_moves: Annotated[int, typer.Argument(min=0, help="Number of moves to download in million moves")],
    min_elo: Annotated[int, typer.Option(min=1, help="Minimum elo required to select a game")] = 2000,
    min_full_moves: Annotated[int, typer.Option(min=1, help="Minimum number of moves to select a game")] = 30,
    data_dir: Annotated[Path, typer.Option(file_okay=False, help="Repisitory to download datasets")] = Path("data"),
) -> None:
    output_directory = _create_output_directory(data_dir, min_elo, min_full_moves)
    _select_until_target(output_directory, million_full_moves * 10**6, min_elo, min_full_moves)

    print(f"Dataset created in {output_directory.as_posix()}")


def _create_output_directory(data_dir: Path, min_elo: int, min_full_moves: int) -> Path:
    folder_name = f"{min_elo}elo-{min_full_moves}m"
    folder_path = data_dir / "selected" / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path


def _select_until_target(output_directory: Path, nb_full_moves: int, min_elo: int, min_full_moves: int) -> None:
    full_moves_counter = 0

    with Progress(console=err_output) as progress:
        task = progress.add_task("Selecting...", total=nb_full_moves)
        for filepath, output_name in _list_month_path(HF_GAMES_DATASET):
            if full_moves_counter >= nb_full_moves:
                return

            if _is_month_already_selected(output_directory, output_name):
                full_moves_counter += _compute_full_moves_in_file(output_directory, output_name)
                progress.update(task, completed=full_moves_counter)
                continue

            selected_full_moves = _select_month(
                filepath, output_directory, output_name, min_elo, min_full_moves, task, progress
            )

            full_moves_counter += selected_full_moves


def _select_month(
    filepath: str,
    output_directory: Path,
    output_name: str,
    min_elo: int,
    min_full_moves: int,
    task: TaskID,
    progress: Progress,
) -> int:
    selected_games: list[pl.DataFrame] = []
    selected_full_moves = 0

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(_select_file, filename, min_elo, min_full_moves)
            for filename in _list_filename_per_filepath(filepath)
        ]

        for future in as_completed(futures):
            try:
                new_games, new_moves, invalid_games = future.result()
            except Exception as error:
                pool.shutdown(cancel_futures=True)
                raise error

            selected_full_moves += new_moves
            selected_games.append(new_games)

            if invalid_games > 0:
                print(f"{invalid_games} games excluded")

            progress.update(task, advance=new_moves)

    temporary_path = output_directory / f"{output_name}.tmp"

    selected_dataframe = pl.concat(selected_games)
    selected_dataframe.write_parquet(temporary_path)
    temporary_path.replace(output_directory / output_name)

    return selected_full_moves


def _list_month_path(hf_link: str) -> Iterable[tuple[str, str]]:
    from huggingface_hub import HfFileSystem

    file_system = HfFileSystem()
    month_path = sorted(file_system.glob(f"datasets/{hf_link}/data/year=*/month=*"), reverse=True)
    output_names = [f"{_partition_month(file_path)}.parquet" for file_path in month_path]
    return zip(month_path, output_names, strict=True)


def _partition_month(file_path: str) -> str:
    matches = re.findall(r".*year=(\d+)/month=(\d+)", file_path)
    return "-".join(matches[0])


def _list_filename_per_filepath(filepath: str) -> Iterable[str]:
    from huggingface_hub import HfFileSystem

    file_system = HfFileSystem()
    paths = file_system.glob(f"{filepath}/*.parquet")
    filepaths = [re.findall(r"(data/.*)", path)[0] for path in paths]
    return filepaths


def _is_month_already_selected(output_directory: Path, output_name: str) -> bool:
    return (output_directory / output_name).exists()


def _compute_full_moves_in_file(output_directory: Path, filename: str) -> int:
    data_frame = pl.read_parquet(output_directory / filename)
    return data_frame.select(pl.col("full_moves")).sum().item()


def _select_file(filename: str, min_elo: int, min_full_moves: int) -> tuple[pl.DataFrame, int, int]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id=HF_GAMES_DATASET, repo_type="dataset", filename=filename, local_dir="/tmp/staging"
    )

    games = (
        pl.scan_parquet(local_path)
        .filter(pl.col("WhiteElo").ge(min_elo) & pl.col("BlackElo").ge(min_elo))
        .filter(pl.col("Termination") != "Time forfeit")
        .filter(pl.col("Event").str.contains("Rated (Rapid|Classical)"))
        .with_columns(pl.col("movetext").str.extract(r".* (\d+)\.\.\.\s").cast(pl.Int16).alias("full_moves"))
        .filter(pl.col("full_moves").ge(min_full_moves))
        .with_columns(
            pl.col("movetext")
            .str.replace_all(r"\S*$", "")
            .str.replace_all(r"\{.*?\}", "")
            .str.replace_all(r"\d+\.{1,3}", "")
            .str.replace_all(r"\s{2,}", " ")
            .str.replace_all(r"[?!]", "")
            .str.strip_chars(" ")
            .str.split(" ", inclusive=False)
            .alias("moves")
        )
        .with_columns(
            (
                (pl.col("moves").list.len() == 2 * pl.col("full_moves"))
                | (pl.col("moves").list.len() == 2 * pl.col("full_moves") + 1)
            ).alias("check_len")
        )
        .with_columns(
            pl.col("moves")
            .list.eval(pl.element().str.contains(r"^[a-h1-8KQRBNOx\-=+#]+$"))
            .list.all()
            .alias("check_san")
        )
        .select(pl.col(["moves", "full_moves", "check_len", "check_san"]))
        .collect(engine="streaming")
    )

    invalid = games.filter(~pl.col("check_len") | ~pl.col("check_san"))

    Path(local_path).unlink()

    games = games.filter(pl.col("check_len") & pl.col("check_san")).select(pl.col(["moves", "full_moves"]))
    full_move_count = games.select(pl.col("full_moves")).sum().item()

    return games, full_move_count, invalid.height
