from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor


@dataclass(frozen=True, slots=True)
class StepResult[StateT]:
    output: Float[Tensor, "batch seq dimension"]
    state: StateT
