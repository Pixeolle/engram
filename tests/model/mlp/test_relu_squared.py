import torch

from engram.model.mlp.relu_squared import ReLUSquared


def test_matches_hand_computed_values() -> None:
    mlp = ReLUSquared(in_features=3, out_features=3, hidden_features=3)
    with torch.no_grad():
        mlp.first_layer.weight.copy_(torch.eye(3))
        mlp.second_layer.weight.copy_(torch.eye(3))
    x = torch.tensor([-2.0, 0.0, 3.0])

    y = mlp(x)

    torch.testing.assert_close(y, torch.tensor([0.0, 0.0, 9.0]))
