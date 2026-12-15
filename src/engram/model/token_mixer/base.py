from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor


@dataclass(frozen=True, slots=True)
class StepResult[StateT]:
    output: Float[Tensor, "batch sequence dimension"]
    state: StateT


class TokenMixer[StateT](ABC, nn.Module):
    @abstractmethod
    def forward(
        self, x: Float[Tensor, "batch sequence dimension"], state: StateT | None = None
    ) -> StepResult[StateT]: ...
