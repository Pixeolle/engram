import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .base import MLP


class ReLUSquared(MLP):
    def __init__(self, in_features: int, out_features: int, hidden_features: int, bias: bool = False):
        super().__init__(in_features, out_features, hidden_features, bias)

    def forward(self, x: Float[Tensor, "*batch in_features"]) -> Float[Tensor, "*batch out_features"]:
        y = self.first_layer(x)
        y = torch.pow(F.relu(y), 2)
        return self.second_layer(y)
