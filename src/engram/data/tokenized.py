from dataclasses import dataclass

METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class TokenizedMetadata:
    tokenizer_name: str
    vocab_size: int
    missing_target_id: int
    tokens_dtype: str
    num_games: int
    num_tokens: int
    min_elo: int
    min_full_moves: int
