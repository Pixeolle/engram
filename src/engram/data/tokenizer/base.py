from abc import ABC, abstractmethod
from enum import StrEnum

import polars as pl


class SpecialToken(StrEnum):
    @classmethod
    def texts(cls) -> list[str]:
        return [special_token.value for special_token in cls]


class Tokenizer(ABC):
    @staticmethod
    @abstractmethod
    def name() -> str: ...

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @property
    @abstractmethod
    def special_ids(self) -> frozenset[int]: ...

    @property
    @abstractmethod
    def start_id(self) -> int: ...

    @property
    @abstractmethod
    def end_id(self) -> int: ...

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """text: UCI moves separeted by spaces"""
        ...

    @abstractmethod
    def decode(self, ids: list[int]) -> str: ...

    @abstractmethod
    def encode_expr(self, column: pl.Expr) -> pl.Expr: ...
