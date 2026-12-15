from dataclasses import asdict
from functools import partial

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from engram.model.token_mixer.base import TokenMixer
from engram.model.token_mixer.causal_multihead_attention import CausalMultiheadAttention

MODEL_DIM = 8


@pytest.fixture(
    params=[
        pytest.param(
            partial(CausalMultiheadAttention, model_dim=MODEL_DIM, num_heads=2, head_dim=4, dropout=0.0),
            id="causal_mha",
        ),
    ],
)
def token_mixer(request: pytest.FixtureRequest) -> TokenMixer:
    return request.param().eval()


@pytest.mark.parametrize(("batch", "seq"), [(1, 5), (2, 3)])
def test_incremental_matches_full(token_mixer: TokenMixer, batch: int, seq: int) -> None:
    tokens = torch.randn(size=(batch, seq, MODEL_DIM))

    with torch.no_grad():
        all_in_one_result = token_mixer(tokens)
        step_by_step_result_output, step_by_step_result_state = run_sequence_by_token(tokens, token_mixer)

    torch.testing.assert_close(all_in_one_result.output, step_by_step_result_output)
    torch.testing.assert_close(asdict(all_in_one_result.state), asdict(step_by_step_result_state))


def run_sequence_by_token[StateT](
    tokens: Float[Tensor, "batch seq model_dim"], token_mixer: TokenMixer[StateT]
) -> tuple[Float[Tensor, "batch seq model_dim"], TokenMixer[StateT]]:
    state = None
    outputs = []
    for token in tokens.split(1, dim=-2):
        step_result = token_mixer(token, state)
        state = step_result.state
        outputs.append(step_result.output)

    return torch.cat(outputs, dim=-2), state
