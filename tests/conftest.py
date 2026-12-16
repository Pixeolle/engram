from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from typing import Any

import pytest
import torch
from torch import Tensor

from engram.model.step_result import StepResult


def _run_step_by_step[StateT](
    module: Callable[[Tensor, StateT | None], StepResult[StateT]], inputs: Tensor
) -> StepResult[StateT]:
    state: StateT | None = None
    outputs = []
    for step in inputs.split(1, dim=1):
        result = module(step, state)
        state = result.state
        outputs.append(result.output)
    assert state is not None
    return StepResult(output=torch.cat(outputs, dim=1), state=state)


def _comparable(state: Any) -> Any:
    if is_dataclass(state):
        return asdict(state)
    if isinstance(state, tuple):
        return tuple(_comparable(item) for item in state)
    return state


@pytest.fixture
def step_by_step() -> Callable[..., StepResult[Any]]:
    return _run_step_by_step


@pytest.fixture
def comparable() -> Callable[[Any], Any]:
    return _comparable
