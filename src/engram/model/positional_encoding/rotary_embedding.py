import einx
import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor


class RoPE(nn.Module):
    def __init__(self, base: int, head_dim: int):
        super().__init__()

        self.head_dim = head_dim
        self.register_buffer("thetas", base ** (-2 * torch.arange(head_dim // 2) / head_dim), persistent=False)

        if self.head_dim & 1 != 0:
            raise ValueError(f"head_dim should be even ({self.head_dim})")

    def forward(
        self, q: Float[Tensor, "batch head seq head_dim"], k: Float[Tensor, "batch head seq head_dim"], position: int
    ) -> tuple[Float[Tensor, "batch head seq head_dim"], Float[Tensor, "batch head seq head_dim"]]:
        seq = q.shape[2]

        positions = position + torch.arange(seq, device=q.device)
        angles = einx.multiply("positions, thetas -> positions thetas", positions, self.thetas)

        cosine_values = torch.cos(angles).to(dtype=q.dtype)
        sine_values = torch.sin(angles).to(dtype=q.dtype)

        return (
            self._apply_rotation(q, cosine_values, sine_values),
            self._apply_rotation(k, cosine_values, sine_values),
        )

    def _apply_rotation(
        self,
        x: Float[Tensor, "batch head seq head_dim"],
        cosine_values: Float[Tensor, "positions thetas"],
        sine_values: Float[Tensor, "positions thetas"],
    ) -> Float[Tensor, "batch head seq head_dim"]:

        first_half = x[..., : self.head_dim // 2]
        second_half = x[..., self.head_dim // 2 :]

        return torch.concat(
            [
                first_half * cosine_values - second_half * sine_values,
                first_half * sine_values + second_half * cosine_values,
            ],
            dim=-1,
        )
