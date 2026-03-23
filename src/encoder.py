import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .ffn import FeedForward
from .config import D_MODEL, D_FF, N_HEADS, N_LAYERS


class EncoderBlock(nn.Module):
    # fluxo: X -> MultiHeadSelfAttn -> Add&Norm -> FFN -> Add&Norm -> X'

    def __init__(self, d_model: int, d_ff: int, n_heads: int) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn       = FeedForward(d_model, d_ff)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # sub-camada 1: atenção bidirecional + conexão residual + LayerNorm
        attn_out = self.self_attn(X, X, X, mask)
        X = self.norm1(X + attn_out)

        # sub-camada 2: FFN + conexão residual + LayerNorm
        ffn_out = self.ffn(X)
        X = self.norm2(X + ffn_out)
        return X


class TransformerEncoder(nn.Module):
    # empilha N EncoderBlocks e contextualiza bidirecionalmente a sequência
    # retorna a matriz de memória Z: [batch, seq_enc, d_model]

    def __init__(
        self,
        d_model:  int = D_MODEL,
        d_ff:     int = D_FF,
        n_heads:  int = N_HEADS,
        n_layers: int = N_LAYERS,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, d_ff, n_heads) for _ in range(n_layers)
        ])

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            X = block(X, mask)
        return X  # Z: memória do encoder
