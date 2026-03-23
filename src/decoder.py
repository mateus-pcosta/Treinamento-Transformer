import torch
import torch.nn as nn

from .attention import MultiHeadAttention, create_causal_mask
from .ffn import FeedForward
from .config import D_MODEL, D_FF, N_HEADS, N_LAYERS


class DecoderBlock(nn.Module):
    # fluxo: Y -> MaskedSelfAttn -> Add&Norm -> CrossAttn -> Add&Norm -> FFN -> Add&Norm -> Y'

    def __init__(self, d_model: int, d_ff: int, n_heads: int) -> None:
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn       = MultiHeadAttention(d_model, n_heads)
        self.ffn              = FeedForward(d_model, d_ff)
        self.norm1            = nn.LayerNorm(d_model)
        self.norm2            = nn.LayerNorm(d_model)
        self.norm3            = nn.LayerNorm(d_model)

    def forward(
        self,
        Y: torch.Tensor,            # [batch, seq_dec, d_model]
        encoder_out: torch.Tensor,  # [batch, seq_enc, d_model]
        causal_mask: torch.Tensor,  # [seq_dec, seq_dec]
    ) -> torch.Tensor:
        # sub-camada 1: masked self-attention — bloqueia tokens futuros
        masked_out = self.masked_self_attn(Y, Y, Y, causal_mask)
        Y = self.norm1(Y + masked_out)

        # sub-camada 2: cross-attention — Q do decoder, K e V do encoder
        cross_out = self.cross_attn(Y, encoder_out, encoder_out, mask=None)
        Y = self.norm2(Y + cross_out)

        # sub-camada 3: FFN + residual + LayerNorm
        ffn_out = self.ffn(Y)
        Y = self.norm3(Y + ffn_out)
        return Y


class TransformerDecoder(nn.Module):
    # empilha N DecoderBlocks e ao final projeta para o vocabulário

    def __init__(
        self,
        d_model:    int = D_MODEL,
        d_ff:       int = D_FF,
        n_heads:    int = N_HEADS,
        n_layers:   int = N_LAYERS,
        vocab_size: int = 1000,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, d_ff, n_heads) for _ in range(n_layers)
        ])
        # projeção linear: d_model -> vocab_size (logits brutos)
        self.proj_out = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        Y: torch.Tensor,            # [batch, seq_dec, d_model]
        encoder_out: torch.Tensor,  # [batch, seq_enc, d_model]
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        seq_len     = Y.shape[1]
        causal_mask = create_causal_mask(seq_len).to(Y.device)

        for block in self.blocks:
            Y = block(Y, encoder_out, causal_mask)

        if return_all_logits:
            # treinamento: logits para todas as posições [batch, seq_dec, vocab_size]
            return self.proj_out(Y)
        else:
            # inferência: logits apenas do último token [batch, vocab_size]
            return self.proj_out(Y[:, -1, :])
