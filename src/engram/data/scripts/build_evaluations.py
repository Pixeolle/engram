import re
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import HfFileSystem, hf_hub_download

HF_EVALUATIONS_DATASET = "Lichess/chess-position-evaluations"


def build_evaluations(
    data_dir: Annotated[Path, typer.Option(file_okay=False, help="Repisitory to download datasets")] = Path("data"),
) -> None:
    evaluation_dir = _create_output_directory(data_dir)
    _create_evaluation_files(evaluation_dir)


def _create_output_directory(data_dir: Path) -> Path:
    folder_path = data_dir / "evaluations"
    folder_path.mkdir(parents=True, exist_ok=True)

    return folder_path


def _create_evaluation_files(output_dir: Path) -> None:

    for filename in _list_filename_per_file_path(HF_EVALUATIONS_DATASET):
        if (output_dir / filename).exists():
            continue

        _select_file(filename, output_dir)


def _list_filename_per_file_path(hf_link) -> list[str]:
    file_system = HfFileSystem()
    filepaths = file_system.glob(f"datasets/{hf_link}/**/*.parquet")
    return [re.findall(r"(data/.*.parquet)", filepath)[0] for filepath in filepaths]


def _select_file(filename: str, output_dir: Path) -> None:

    local_file = hf_hub_download(
        HF_EVALUATIONS_DATASET, repo_type="dataset", filename=filename, local_dir="/tmp/staging"
    )

    _deduplicate_fen(
        pl.scan_parquet(local_file)
        .with_columns(pl.col("line").str.extract(r"(\w*)").alias("move"))
        .select(["fen", "move"])
    ).sink_parquet(output_dir / filename, mkdir=True)

    Path(local_file).unlink()


def _deduplicate_fen(evaluations: pl.LazyFrame) -> pl.LazyFrame:
    return evaluations.unique(
        subset="fen",
        keep="first",  # Car le datasets est déjà trié, le meilleur move est toujours le premier
    )
