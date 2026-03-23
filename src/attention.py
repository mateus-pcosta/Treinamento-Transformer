import math

import torch
import torch.nn as nn


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    d_k = Q.shape[-1]

    # produto escalar escalado por sqrt(d_k) evita saturação do softmax
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    # soma a máscara antes do softmax: -inf -> probabilidade 0 após exp
    if mask is not None:
        scores = scores + mask

    weights = torch.softmax(scores, dim=-1)
    return weights @ V


def create_causal_mask(seq_len: int) -> torch.Tensor:
    # triângulo superior com -inf; diagonal e triângulo inferior ficam em 0
    # tokens futuros recebem probabilidade zero após o softmax
    return torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)


class MultiHeadAttention(nn.Module):
    # atenção multi-cabeça conforme Vaswani et al. (2017)
    # cobre self-attention (Q=K=V=X) e cross-attention (Q=decoder, K=V=encoder)

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model deve ser divisível por n_heads"
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads

        # projeções lineares sem bias (paper original)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        Q_in: torch.Tensor,           # [batch, seq_q, d_model]
        K_in: torch.Tensor,           # [batch, seq_k, d_model]
        V_in: torch.Tensor,           # [batch, seq_k, d_model]
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = Q_in.shape[0]
        seq_q = Q_in.shape[1]
        seq_k = K_in.shape[1]

        def split_heads(x: torch.Tensor, seq: int) -> torch.Tensor:
            # [batch, seq, d_model] -> [batch, n_heads, seq, d_k]
            return x.view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)

        Q = split_heads(self.W_Q(Q_in), seq_q)
        K = split_heads(self.W_K(K_in), seq_k)
        V = split_heads(self.W_V(V_in), seq_k)

        # atenção escalada — máscara causal ou None
        context = scaled_dot_product_attention(Q, K, V, mask)

        # [batch, n_heads, seq_q, d_k] -> [batch, seq_q, d_model]
        context = context.transpose(1, 2).contiguous().view(batch, seq_q, -1)
        return self.W_O(context)
