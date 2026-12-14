import pytest
import torch

from engram.model.mlp.base import MLP
from engram.model.mlp.relu_squared import ReLUSquared
from engram.model.mlp.swiglu import SwiGLU


@pytest.mark.parametrize("mlp_cls", [SwiGLU, ReLUSquared])
@pytest.mark.parametrize(("in_features", "out_features", "hidden_features"), [(8, 4, 16), (3, 3, 7)])
@pytest.mark.parametrize(("batch_size", "sequence_size"), [(2, 5), (4, 6)])
def test_output_shape(
    mlp_cls: type[MLP], in_features: int, out_features: int, hidden_features: int, batch_size: int, sequence_size: int
) -> None:
    mlp = mlp_cls(in_features, out_features, hidden_features)
    x = torch.randn(batch_size, sequence_size, in_features)

    y = mlp(x)

    assert y.shape == (batch_size, sequence_size, out_features)
