import pytest
import torch
from torch import Tensor

from engram.model.block.block_sequence import BlockSequence
from engram.model.block.residual_block import ResidualBlock
from engram.model.mlp.swiglu import SwiGLU
from engram.model.step_result import StepResult
from engram.model.token_mixer.base import TokenMixer
from engram.model.token_mixer.causal_multihead_attention import CausalMultiheadAttention
from engram.model.token_mixer.gated_delta_net_2 import GatedDeltaNet2

MODEL_DIM = 8
NUM_HEADS = 2


class ZeroMixer(TokenMixer[None]):
    def forward(self, x: Tensor, state: None = None) -> StepResult[None]:
        return StepResult(output=torch.zeros_like(x), state=None)


def make_mlp() -> SwiGLU:
    return SwiGLU(in_features=MODEL_DIM, out_features=MODEL_DIM, hidden_features=16)


def make_hybrid_cell() -> BlockSequence:
    return BlockSequence(
        ResidualBlock(
            GatedDeltaNet2(model_dim=MODEL_DIM, num_heads=NUM_HEADS, head_k_dim=4, head_v_dim=6, conv_size=4),
            make_mlp(),
            model_dim=MODEL_DIM,
        ),
        ResidualBlock(
            CausalMultiheadAttention(model_dim=MODEL_DIM, num_heads=NUM_HEADS, head_dim=4, window=3),
            make_mlp(),
            model_dim=MODEL_DIM,
        ),
    )


def make_stack(depth: int = 2) -> BlockSequence:
    return BlockSequence(*(make_hybrid_cell() for _ in range(depth)))


def test_residual_block_is_identity_when_sublayers_output_zero() -> None:
    mlp = make_mlp()
    with torch.no_grad():
        mlp.second_layer.weight.zero_()
    block = ResidualBlock(ZeroMixer(), mlp, model_dim=MODEL_DIM)
    x = torch.randn(2, 5, MODEL_DIM)

    torch.testing.assert_close(block(x).output, x)


@pytest.mark.parametrize(("batch", "seq"), [(1, 5), (2, 7)])
def test_stack_preserves_shape(batch: int, seq: int) -> None:
    x = torch.randn(batch, seq, MODEL_DIM)

    assert make_stack()(x).output.shape == x.shape


def test_stack_state_mirrors_structure() -> None:
    state = make_stack(depth=2)(torch.randn(1, 3, MODEL_DIM)).state

    assert len(state) == 2  # one entry per cell
    assert all(len(cell_state) == 2 for cell_state in state)  # one entry per block of a cell


@pytest.mark.parametrize(("batch", "seq"), [(1, 6), (2, 4)])
def test_stack_incremental_matches_full(step_by_step, comparable, batch: int, seq: int) -> None:
    stack = make_stack().eval()
    x = torch.randn(batch, seq, MODEL_DIM)

    with torch.no_grad():
        full = stack(x)
        incremental = step_by_step(stack, x)

    torch.testing.assert_close(full.output, incremental.output)
    torch.testing.assert_close(comparable(full.state), comparable(incremental.state))
