from abc import ABC, abstractmethod

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from engram.model.step_result import StepResult


class Block[StateT](ABC, nn.Module):
    @abstractmethod
    def forward(self, x: Float[Tensor, "batch seq model_dim"], state: StateT | None = None) -> StepResult[StateT]: ...
