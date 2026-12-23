from itertools import batched

import chess
import polars as pl

from engram.data.tokenizer.base import SpecialToken, Tokenizer


class SquareSpecialToken(SpecialToken):
    START = "<game>"
    END = "</game>"


PROMOTION_TOKENS = [
    f"{chess.square_name(square)}{chess.piece_symbol(piece)}"
    for square in chess.SquareSet(chess.BB_RANK_1 | chess.BB_RANK_8)
    for piece in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
]
TEXTS = SquareSpecialToken.texts() + chess.SQUARE_NAMES + PROMOTION_TOKENS
TOKEN_TO_ID: dict[str, int] = {token: idx for idx, token in enumerate(TEXTS)}


class SquareTokenizer(Tokenizer):
    @staticmethod
    def name() -> str:
        return "square"

    @property
    def vocab_size(self) -> int:
        return len(TEXTS)

    @property
    def start_id(self) -> int:
        return TOKEN_TO_ID[SquareSpecialToken.START]

    @property
    def end_id(self) -> int:
        return TOKEN_TO_ID[SquareSpecialToken.END]

    def encode(self, text: str) -> list[int]:
        uci_moves = text.split()
        return [TOKEN_TO_ID[token] for move in uci_moves for token in (move[:2], move[2:])]

    def decode(self, ids: list[int]) -> str:
        return " ".join([f"{TEXTS[source]}{TEXTS[destination]}" for source, destination in batched(ids, 2)])

    def encode_expr(self, column: pl.Expr) -> pl.Expr:
        first_token = pl.element().str.slice(0, 2)
        second_token = pl.element().str.slice(2)
        splited_tokens = pl.concat_list(first_token, second_token)

        flat_tokens = splited_tokens.explode()
        ids = flat_tokens.replace_strict(TOKEN_TO_ID, return_dtype=pl.UInt8)

        return column.list.eval(ids)
