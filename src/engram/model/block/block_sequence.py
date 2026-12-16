from typing import Any

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from engram.model.block.base import Block
from engram.model.step_result import StepResult


class BlockSequence(Block[tuple[Any, ...]]):
    def __init__(self, *blocks: Block):
        super().__init__()

        self.blocks = nn.ModuleList(blocks)

    def forward(
        self, x: Float[Tensor, "batch seq model_dim"], state: tuple[Any, ...] | None = None
    ) -> StepResult[tuple[Any, ...]]:
        state = state or (None,) * len(self.blocks)
        new_states: tuple[Any, ...] = ()

        for block, block_state in zip(self.blocks, state, strict=True):
            step_result = block(x, block_state)
            new_states += (step_result.state,)
            x = step_result.output

        return StepResult(output=x, state=new_states)
