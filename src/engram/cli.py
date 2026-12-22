import typer

from .data.cli import app as data_app

app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
