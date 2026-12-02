"""Compact FP32 behavioral-cloning policy."""

import torch
from torch import nn

WIDTHS = (16, 32, 32, 3)


class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(n_in, n_out) for n_in, n_out in zip(WIDTHS, WIDTHS[1:])
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            features = torch.relu(layer(features))
        return self.layers[-1](features)


def load_policy(path, device="cpu") -> Policy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy()
    policy.load_state_dict(checkpoint["model"])
    return policy.to(device).eval()
