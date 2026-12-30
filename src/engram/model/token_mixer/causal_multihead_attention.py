from dataclasses import dataclass

import einx
import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from engram.model.positional_encoding.rotary_embedding import RoPE
from engram.model.step_result import StepResult
from engram.model.token_mixer.base import TokenMixer


@dataclass(frozen=True, slots=True)
class KVCache:
    k: Float[Tensor, "batch head seq head_dim"]
    v: Float[Tensor, "batch head seq head_dim"]
    token_count: int

    @classmethod
    def empty(cls, batch: int, head: int, head_dim: int, device: torch.device) -> "KVCache":
        return cls(
            k=torch.empty(size=(batch, head, 0, head_dim), device=device),
            v=torch.empty(size=(batch, head, 0, head_dim), device=device),
            token_count=0,
        )


class CausalMultiheadAttention(TokenMixer[KVCache]):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
        rope_base: int = 10_000,
        window: int | None = None,
    ) -> None:
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.window = window
        self.scale_factor = head_dim**-0.5
        self.qkv_projection = nn.Linear(in_features=model_dim, out_features=3 * num_heads * head_dim)
        self.out_projection = nn.Linear(num_heads * head_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.rope = RoPE(rope_base, head_dim)

    def forward(self, x: Float[Tensor, "batch seq model_dim"], state: KVCache | None = None) -> StepResult[KVCache]:
        batch, seq, _ = x.shape
        state = state or KVCache.empty(batch, self.num_heads, self.head_dim, x.device)
        cache_seq = state.k.shape[2]

        qkv = self.qkv_projection(x)

        q, k, v = einx.id(
            "batch seq ((1 + 1 + 1) head head_dim) -> batch head seq head_dim , batch head seq head_dim , batch head seq head_dim",
            qkv,
            head=self.num_heads,
        )

        q, k = self.rope(q, k, state.token_count)

        k = torch.cat([state.k, k], dim=-2)
        v = torch.cat([state.v, v], dim=-2)

        if self.window is not None:
            idx_to_keep = -self.window + 1
            new_state = KVCache(k[..., idx_to_keep:, :], v[..., idx_to_keep:, :], state.token_count + seq)
        else:
            new_state = KVCache(k, v, state.token_count + seq)

        score = (
            einx.dot("batch head seq1 [head_dim], batch head seq2 [head_dim] -> batch head seq1 seq2", q, k)
            * self.scale_factor
        )

        lower_mask = torch.ones(size=(seq, cache_seq + seq), dtype=torch.bool, device=x.device).tril(cache_seq)
        if self.window is not None:
            upper_mask = torch.ones(size=(seq, cache_seq + seq), dtype=torch.bool, device=x.device).triu(
                cache_seq - self.window + 1
            )
            boolean_mask = lower_mask & upper_mask
        else:
            boolean_mask = lower_mask

        mask = einx.where(
            "seq1 seq2, , -> seq1 seq2",
            boolean_mask,
            0.0,
            -torch.inf,
        )

        weights = einx.softmax("batch head seq1 [seq2]", score + mask)
        context = einx.dot("batch head seq1 [seq2], batch head [seq2] head_dim -> batch head seq1 head_dim", weights, v)

        merged = einx.id("batch head seq head_dim -> batch seq (head head_dim)", context)
        output = self.dropout(self.out_projection(merged))

        return StepResult(output=output, state=new_state)
