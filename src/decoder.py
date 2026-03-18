import math
import torch

from .attention import SelfAttention, CrossAttention, create_causal_mask
from .ffn import FeedForward, layer_norm
from .config import D_MODEL, D_FF, N_LAYERS, VOCAB_SIZE


class DecoderBlock:
    # fluxo: Y → MaskedSelfAttn → Add&Norm → CrossAttn → Add&Norm → FFN → Add&Norm → Y'
    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        self.masked_self_attn = SelfAttention(d_model, seed=seed)
        self.cross_attn       = CrossAttention(d_model, seed=seed + 1)
        self.ffn              = FeedForward(d_model, d_ff, seed=seed + 2)

    def forward(
        self,
        Y: torch.Tensor,           # [batch, seq_dec, d_model]
        encoder_out: torch.Tensor, # [batch, seq_enc, d_model]
    ) -> torch.Tensor:
        seq_len     = Y.shape[1]
        causal_mask = create_causal_mask(seq_len)

        # sub-camada 1: masked self-attention — bloqueia tokens futuros
        masked_out = self.masked_self_attn.forward(Y, mask=causal_mask)
        Y = layer_norm(Y + masked_out)

        # sub-camada 2: cross-attention — Q do decoder, K e V do encoder
        cross_out = self.cross_attn.forward(Y, encoder_out)
        Y = layer_norm(Y + cross_out)

        # sub-camada 3: FFN + residual + LayerNorm
        ffn_out = self.ffn.forward(Y)
        Y = layer_norm(Y + ffn_out)

        return Y


class TransformerDecoder:
    # empilha N DecoderBlocks e ao final projeta para o vocabulário
    def __init__(
        self,
        d_model: int    = D_MODEL,
        d_ff: int       = D_FF,
        vocab_size: int = VOCAB_SIZE,
        n_layers: int   = N_LAYERS,
    ) -> None:
        # seeds deslocados para não colidir com os pesos do encoder
        self.blocks = [
            DecoderBlock(d_model, d_ff, seed=100 + i * 7) for i in range(n_layers)
        ]
        # projeção linear: d_model → vocab_size
        g = torch.Generator()
        g.manual_seed(999)
        self.W_out = torch.randn(d_model, vocab_size, generator=g) * math.sqrt(1.0 / d_model)
        self.b_out = torch.zeros(vocab_size)

    def forward(
        self,
        Y: torch.Tensor,           # [batch, seq_dec, d_model]
        encoder_out: torch.Tensor, # [batch, seq_enc, d_model]
    ) -> torch.Tensor:
        for block in self.blocks:
            Y = block.forward(Y, encoder_out)

        # pega apenas o último token para predizer o próximo
        last_hidden = Y[:, -1, :]                        # [batch, d_model]
        logits      = last_hidden @ self.W_out + self.b_out  # [batch, vocab_size]
        probs       = torch.softmax(logits, dim=-1)          # [batch, vocab_size]

        return probs.squeeze(0)  # [vocab_size]
