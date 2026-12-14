import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .base import MLP


class SwiGLU(MLP):
    def __init__(self, in_features: int, out_features: int, hidden_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, hidden_features, bias)

        self.gate = nn.Linear(in_features, hidden_features, bias)

    def forward(self, x: Float[Tensor, "*batch in_features"]) -> Float[Tensor, "*batch out_features"]:
        y_forward = self.first_layer(x)
        y_gate = F.silu(self.gate(x))
        return self.second_layer(y_gate * y_forward)
