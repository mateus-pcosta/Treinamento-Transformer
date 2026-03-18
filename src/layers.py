import math
import torch


class EmbeddingTable:
    # mapeia IDs de tokens para vetores de d_model dimensões
    # escala 1/sqrt(d_model) mantém a variância dos embeddings estável
    def __init__(self, vocab_size: int, d_model: int, seed: int = 42) -> None:
        g = torch.Generator()
        g.manual_seed(seed)
        self.table = torch.randn(vocab_size, d_model, generator=g) * math.sqrt(1.0 / d_model)

    def lookup(self, token_ids: list[int]) -> torch.Tensor:
        idx = torch.tensor(token_ids, dtype=torch.long)
        return self.table[idx].unsqueeze(0)  # [1, seq_len, d_model]


def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    # codificação posicional sinusoidal: PE(pos, 2i) = sin(pos/10000^(2i/d))
    pe       = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # [1, seq_len, d_model]
