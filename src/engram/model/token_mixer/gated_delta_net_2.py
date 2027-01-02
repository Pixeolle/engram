from dataclasses import dataclass

import einx
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from engram.model.step_result import StepResult
from engram.model.token_mixer.base import TokenMixer
from engram.model.token_mixer.gated_delta_rule_2 import gated_delta_rule_2_chunk, gated_delta_rule_2_recurrent


@dataclass(frozen=True, slots=True)
class GDN2State:
    memory: Float[Tensor, "batch head dim_k dim_v"]
    conv_buffer: Float[Tensor, "batch buffer_size channel"]

    @classmethod
    def empty(
        cls, batch: int, num_heads: int, dim_k: int, dim_v: int, buffer_size: int, device: torch.device
    ) -> "GDN2State":
        return cls(
            memory=torch.zeros(size=(batch, num_heads, dim_k, dim_v), device=device),
            conv_buffer=torch.zeros(size=(batch, buffer_size, num_heads * (2 * dim_k + dim_v)), device=device),
        )


class GatedDeltaNet2(TokenMixer[GDN2State]):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_size: int,
        bias: bool = True,
        decay_bias: bool = True,
    ) -> None:
        super().__init__()

        self.num_heads = num_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.buffer_size = conv_size - 1

        self.qkv_projection = nn.Linear(
            in_features=model_dim, out_features=num_heads * (2 * head_k_dim + head_v_dim), bias=bias
        )
        self.qkv_short_conv = ShortConvolution(channels=num_heads * (2 * head_k_dim + head_v_dim), conv_size=conv_size)
        self.decay_projection = nn.Linear(in_features=model_dim, out_features=num_heads * head_k_dim, bias=decay_bias)
        self.erase_projection = nn.Linear(in_features=model_dim, out_features=num_heads * head_k_dim, bias=bias)
        self.write_projection = nn.Linear(in_features=model_dim, out_features=num_heads * head_v_dim, bias=bias)
        self.norm = nn.RMSNorm(head_v_dim)
        self.output_gate_projection = nn.Linear(in_features=model_dim, out_features=num_heads * head_v_dim, bias=bias)
        self.output_projection = nn.Linear(in_features=num_heads * head_v_dim, out_features=model_dim, bias=bias)

        self.a_log = nn.Parameter(torch.randn(size=(num_heads, head_k_dim)))

    def forward(self, x: Float[Tensor, "batch seq model_dim"], state: GDN2State | None = None) -> StepResult[GDN2State]:
        batch, seq, _ = x.shape
        state = state or GDN2State.empty(
            batch, self.num_heads, self.head_k_dim, self.head_v_dim, self.buffer_size, x.device
        )

        qkv = self.qkv_projection(x)
        qkv, new_conv_buffer = self.qkv_short_conv(qkv, state.conv_buffer)
        qkv = F.silu(qkv)

        q, k, v = einx.id(
            "batch seq (head (q + k + v)) -> batch head seq q, batch head seq k, batch head seq v",
            qkv,
            head=self.num_heads,
            q=self.head_k_dim,
            k=self.head_k_dim,
            v=self.head_v_dim,
        )
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        g = self._compute_g(self._to_heads(self.decay_projection(x)))
        b = F.sigmoid(self._to_heads(self.erase_projection(x)))
        w = F.sigmoid(self._to_heads(self.write_projection(x)))

        if seq <= 1 or x.device == "cpu":
            score, new_memory = gated_delta_rule_2_recurrent(q, k, v, g, b, w, state.memory)
        else:
            score, new_memory = gated_delta_rule_2_chunk(q, k, v, g, b, w, state.memory)

        new_state = GDN2State(memory=new_memory, conv_buffer=new_conv_buffer)

        normalized_score = self.norm(score)
        output_gate = F.silu(self.output_gate_projection(x))

        output = self.output_projection(self._merge_heads(normalized_score) * output_gate)

        return StepResult(output=output, state=new_state)

    def _compute_g(self, decay: Float[Tensor, "batch head seq dim_k"]) -> Float[Tensor, "batch head seq dim_k"]:
        return einx.multiply("batch head seq dim_k, head dim_k", F.softplus(decay), -torch.exp(self.a_log))

    def _to_heads(self, x: Float[Tensor, "batch seq channel"]) -> Float[Tensor, "batch head seq dim"]:
        return einx.id("batch seq (head dim) -> batch head seq dim", x, head=self.num_heads)

    def _merge_heads(self, x: Float[Tensor, "batch head seq dim"]) -> Float[Tensor, "batch seq channel"]:
        return einx.id("batch head seq dim -> batch seq (head dim)", x, head=self.num_heads)


class ShortConvolution(nn.Module):
    def __init__(self, channels: int, conv_size: int) -> None:
        super().__init__()

        self.conv_size = conv_size
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=conv_size, groups=channels)

    def forward(
        self, x: Float[Tensor, "... seq dim"], buffer: Float[Tensor, "... buffer_size dim"]
    ) -> tuple[Float[Tensor, "... seq dim"], Float[Tensor, "... buffer_size dim"]]:
        extended = torch.cat([buffer, x], dim=-2)
        new_buffer = extended[..., -(self.conv_size - 1) :, :]

        y = self.conv(extended.mT).mT
        return y, new_buffer
