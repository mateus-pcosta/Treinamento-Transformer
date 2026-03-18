import math
import torch

from .config import LAYER_NORM_EPS


def layer_norm(X: torch.Tensor, eps: float = LAYER_NORM_EPS) -> torch.Tensor:
    # normaliza ao longo do eixo de features (dim=-1), não do batch
    mean = X.mean(dim=-1, keepdim=True)
    var  = X.var(dim=-1, keepdim=True, unbiased=False)
    return (X - mean) / torch.sqrt(var + eps)


class FeedForward:
    # FFN(x) = max(0, xW1 + b1)W2 + b2
    # W1 expande d_model → d_ff; W2 projeta de volta d_ff → d_model
    def __init__(self, d_model: int, d_ff: int, seed: int = 1) -> None:
        g = torch.Generator()
        g.manual_seed(seed)
        scale1 = math.sqrt(2.0 / d_model)
        scale2 = math.sqrt(2.0 / d_ff)
        self.W1 = torch.randn(d_model, d_ff,    generator=g) * scale1
        self.b1 = torch.zeros(d_ff)
        self.W2 = torch.randn(d_ff,    d_model, generator=g) * scale2
        self.b2 = torch.zeros(d_model)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(X @ self.W1 + self.b1)  # expansão + ReLU
        return hidden @ self.W2 + self.b2            # projeção de volta
