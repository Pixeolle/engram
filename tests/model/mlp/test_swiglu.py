import torch

from engram.model.mlp.swiglu import SwiGLU


def test_matches_hand_computed_values() -> None:
    mlp = SwiGLU(in_features=3, out_features=3, hidden_features=3)
    with torch.no_grad():
        mlp.first_layer.weight.copy_(torch.eye(3))
        mlp.gate.weight.copy_(torch.eye(3))
        mlp.second_layer.weight.copy_(torch.eye(3))
    x = torch.tensor([-1.0, 0.0, 2.0])

    y = mlp(x)

    torch.testing.assert_close(y, torch.tensor([0.2689414, 0.0, 3.5231883]))
