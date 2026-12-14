from abc import ABC, abstractmethod

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor


class MLP(ABC, nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_features: int, bias: bool = False) -> None:
        super().__init__()

        self.first_layer = nn.Linear(in_features, hidden_features, bias)
        self.second_layer = nn.Linear(hidden_features, out_features, bias)

    @abstractmethod
    def forward(self, x: Float[Tensor, "*batch in_features"]) -> Float[Tensor, "*batch out_features"]: ...
