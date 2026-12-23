import typer

from .scripts.annotate_games import annotate
from .scripts.build_evaluations import build_evaluations
from .scripts.select_games import select
from .scripts.tokenize import tokenize

app = typer.Typer(no_args_is_help=True, help="Tools to create datasets")

app.command("select")(select)
app.command("build-evaluations")(build_evaluations)
app.command("annotate")(annotate)
app.command("tokenize")(tokenize)
