from abc import ABC, abstractmethod

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from engram.model.token_mixer.base import StepResult


class Block[StateT](ABC, nn.Module):
    @abstractmethod
    def forward(self, x: Float[Tensor, "batch seq model_dim"], states: StateT | None = None) -> StepResult[StateT]: ...
