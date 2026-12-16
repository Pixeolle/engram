import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from engram.model.block.base import Block
from engram.model.mlp.base import MLP
from engram.model.step_result import StepResult
from engram.model.token_mixer.base import TokenMixer


class ResidualBlock[StateT](Block[StateT]):
    def __init__(self, token_mixer: TokenMixer[StateT], mlp: MLP, model_dim: int) -> None:
        super().__init__()

        self.token_mixer_norm = nn.RMSNorm(model_dim)
        self.token_mixer = token_mixer
        self.mlp_norm = nn.RMSNorm(model_dim)
        self.mlp = mlp

    def forward(self, x: Float[Tensor, "batch seq model_dim"], states: StateT | None = None) -> StepResult[StateT]:
        mixed = self.token_mixer(self.token_mixer_norm(x), states)
        x = x + mixed.output
        x = x + self.mlp(self.mlp_norm(x))
        return StepResult(output=x, state=mixed.state)
