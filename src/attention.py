import math
import torch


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


class SelfAttention:
    def __init__(self, d_model: int, seed: int = 0) -> None:
        g = torch.Generator()
        g.manual_seed(seed)
        scale = math.sqrt(2.0 / d_model)
        self.W_Q = torch.randn(d_model, d_model, generator=g) * scale
        self.W_K = torch.randn(d_model, d_model, generator=g) * scale
        self.W_V = torch.randn(d_model, d_model, generator=g) * scale

    def forward(
        self, X: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        Q = X @ self.W_Q
        K = X @ self.W_K
        V = X @ self.W_V
        return scaled_dot_product_attention(Q, K, V, mask)


class CrossAttention:
    # Q vem do estado do decoder; K e V vêm da saída do encoder
    def __init__(self, d_model: int, seed: int = 0) -> None:
        g = torch.Generator()
        g.manual_seed(seed)
        scale = math.sqrt(2.0 / d_model)
        self.W_Q = torch.randn(d_model, d_model, generator=g) * scale
        self.W_K = torch.randn(d_model, d_model, generator=g) * scale
        self.W_V = torch.randn(d_model, d_model, generator=g) * scale

    def forward(
        self,
        decoder_state: torch.Tensor,  # [batch, seq_dec, d_model]
        encoder_out: torch.Tensor,    # [batch, seq_enc, d_model]
    ) -> torch.Tensor:
        Q = decoder_state @ self.W_Q
        K = encoder_out   @ self.W_K
        V = encoder_out   @ self.W_V
        # sem máscara: o decoder enxerga todos os tokens do encoder
        return scaled_dot_product_attention(Q, K, V, mask=None)
