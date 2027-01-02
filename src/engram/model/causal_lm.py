from collections import namedtuple

import torch.nn as nn
from jaxtyping import Int
from torch import Tensor

from engram.model.block.base import Block
from engram.model.step_result import StepResult

ParameterGroups = namedtuple("ParameterGroups", ["default", "projection"])


class CausalLM[StateT](nn.Module):
    def __init__(self, block: Block[StateT], model_dim: int, vocab_size: int) -> None:
        super().__init__()

        self.embedding_table = nn.Embedding(num_embeddings=vocab_size, embedding_dim=model_dim)
        self.block = block
        self.head = nn.Sequential(nn.RMSNorm(model_dim), nn.Linear(in_features=model_dim, out_features=vocab_size))

    def forward(self, ids: Int[Tensor, "batch seq"], state: StateT | None = None) -> StepResult[StateT]:
        embeddings = self.embedding_table(ids)
        step_result = self.block(embeddings, state)
        output = self.head(step_result.output)
        return StepResult(output=output, state=step_result.state)

    @property
    def size(self):
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def parameter_groups(self) -> ParameterGroups: ...
