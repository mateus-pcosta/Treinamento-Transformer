import torch
import torch.nn as nn


class FeedForward(nn.Module):
    # FFN(x) = max(0, xW1 + b1)W2 + b2
    # W1 expande d_model -> d_ff; W2 projeta de volta d_ff -> d_model

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(X)))
