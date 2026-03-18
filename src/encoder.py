import torch

from .attention import SelfAttention
from .ffn import FeedForward, layer_norm
from .config import D_MODEL, D_FF, N_LAYERS


class EncoderBlock:
    # fluxo: X → SelfAttention -> Add&Norm → FFN -> Add&Norm → X'
    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        self.self_attn = SelfAttention(d_model, seed=seed)
        self.ffn       = FeedForward(d_model, d_ff, seed=seed + 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # sub-camada 1: atenção bidirecional + conexão residual + LayerNorm
        attn_out = self.self_attn.forward(X, mask=None)
        X = layer_norm(X + attn_out)

        # sub-camada 2: FFN + conexão residual + LayerNorm
        ffn_out = self.ffn.forward(X)
        X = layer_norm(X + ffn_out)

        return X


class TransformerEncoder:
    # empilha N EncoderBlocks e contextualiza bidirecionalmente a sequência
    # retorna a matriz de memória Z: [batch, seq_enc, d_model]
    def __init__(
        self, d_model: int = D_MODEL, d_ff: int = D_FF, n_layers: int = N_LAYERS
    ) -> None:
        self.blocks = [EncoderBlock(d_model, d_ff, seed=i * 7) for i in range(n_layers)]

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        print(f"  [Encoder] input  shape: {tuple(X.shape)}")
        for i, block in enumerate(self.blocks):
            X = block.forward(X)
            print(f"  [Encoder] bloco {i + 1}  shape: {tuple(X.shape)}")
        print(f"  [Encoder] saida Z shape: {tuple(X.shape)}")
        return X  # Z
