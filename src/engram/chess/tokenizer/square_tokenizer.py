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
SPECIAL_IDS: frozenset[int] = frozenset({TOKEN_TO_ID[special_token] for special_token in SquareSpecialToken})
SPECIAL_TOKENS: frozenset[str] = frozenset(SquareSpecialToken.texts())


class SquareTokenizer(Tokenizer):
    @staticmethod
    def name() -> str:
        return "square"

    @property
    def vocab_size(self) -> int:
        return len(TEXTS)

    @property
    def special_ids(self) -> frozenset[int]:
        return SPECIAL_IDS

    @property
    def start_id(self) -> int:
        return TOKEN_TO_ID[SquareSpecialToken.START]

    @property
    def end_id(self) -> int:
        return TOKEN_TO_ID[SquareSpecialToken.END]

    def encode(self, text: str) -> list[int]:
        words = text.split()
        ids: list[int] = []

        for word in words:
            if word in SPECIAL_TOKENS:
                ids.append(TOKEN_TO_ID[word])
                continue

            source, destination = word[:2], word[2:]
            ids.extend([TOKEN_TO_ID[source], TOKEN_TO_ID[destination]])

        return ids

    def decode(self, ids: list[int]) -> str:
        words: list[str] = []
        is_source_uci_token = True

        for token_id in ids:
            if is_source_uci_token:
                words.append(TEXTS[token_id])
            else:
                words[-1] += TEXTS[token_id]

            is_source_uci_token = token_id in self.special_ids or not is_source_uci_token

        return " ".join(words)

    def encode_expr(self, column: pl.Expr) -> pl.Expr:
        first_token = pl.element().str.slice(0, 2)
        second_token = pl.element().str.slice(2)
        splited_tokens = pl.concat_list(first_token, second_token)

        flat_tokens = splited_tokens.explode()
        ids = flat_tokens.replace_strict(TOKEN_TO_ID, return_dtype=pl.UInt8)

        return column.list.eval(ids)
