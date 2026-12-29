from enum import StrEnum

from engram.chess.tokenizer.square_tokenizer import SquareTokenizer
from engram.data.tokenizer.base import Tokenizer


class AvailableTokenizer(StrEnum):
    tokenizer_cls: type[Tokenizer]

    def __new__(cls, tokenizer_cls: type[Tokenizer]) -> "AvailableTokenizer":
        tokenizer_name = str.__new__(cls, tokenizer_cls.name())
        tokenizer_name._value_ = tokenizer_cls.name()
        tokenizer_name.tokenizer_cls = tokenizer_cls
        return tokenizer_name

    SQUARE = SquareTokenizer
