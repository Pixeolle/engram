from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from itertools import product

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from engram.model.token_mixer.base import TokenMixer
from engram.model.token_mixer.causal_multihead_attention import CausalMultiheadAttention
from engram.model.token_mixer.gated_delta_net_2 import GatedDeltaNet2


def grid(cls, **axes):
    for values in product(*axes.values()):
        kwargs = dict(zip(axes, values, strict=True))
        label = "-".join(f"{key}={value}" for key, value in kwargs.items())
        yield pytest.param(partial(cls, **kwargs), id=f"{cls.__name__}[{label}]")


@pytest.fixture(
    params=[
        *grid(CausalMultiheadAttention, head_dim=[4, 8], dropout=[0.0], window=[None, 4]),
        *grid(GatedDeltaNet2, head_k_dim=[10, 15], head_v_dim=[12, 16], conv_size=[4, 6]),
    ],
)
def token_mixer_func(request: pytest.FixtureRequest) -> Callable[[int, int], TokenMixer]:
    return request.param


@pytest.mark.parametrize(("model_dim", "num_heads"), [(5, 2), (8, 3)])
@pytest.mark.parametrize(("batch", "seq"), [(1, 5), (2, 3)])
def test_incremental_matches_full(
    token_mixer_func: Callable[..., TokenMixer],
    batch: int,
    seq: int,
    model_dim: int,
    num_heads: int,
) -> None:
    token_mixer = token_mixer_func(model_dim=model_dim, num_heads=num_heads).eval()
    tokens = torch.randn(size=(batch, seq, model_dim))

    with torch.no_grad():
        all_in_one_result = token_mixer(tokens)
        step_by_step_result_output, step_by_step_result_state = run_sequence_by_token(tokens, token_mixer)

    torch.testing.assert_close(all_in_one_result.output, step_by_step_result_output)
    torch.testing.assert_close(asdict(all_in_one_result.state), asdict(step_by_step_result_state))


def run_sequence_by_token[StateT](
    tokens: Float[Tensor, "batch seq model_dim"], token_mixer: TokenMixer[StateT]
) -> tuple[Float[Tensor, "batch seq model_dim"], StateT]:
    state = None
    outputs = []
    for token in tokens.split(1, dim=-2):
        step_result = token_mixer(token, state)
        state = step_result.state
        outputs.append(step_result.output)

    assert state is not None
    return torch.cat(outputs, dim=-2), state


@pytest.mark.parametrize(("model_dim", "num_heads"), [(5, 2), (8, 3)])
@pytest.mark.parametrize(("batch", "seq"), [(5, 3), (2, 8)])
def test_output_shape(
    token_mixer_func: Callable[..., TokenMixer],
    batch: int,
    seq: int,
    model_dim: int,
    num_heads: int,
) -> None:
    token_mixer = token_mixer_func(model_dim=model_dim, num_heads=num_heads).eval()
    tokens = torch.randn(size=(batch, seq, model_dim))
    step_result = token_mixer(tokens)

    assert step_result.output.shape == tokens.shape
