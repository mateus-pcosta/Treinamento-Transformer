import math

import torch
import torch.nn as nn


class EmbeddingTable(nn.Module):
    # mapeia IDs de tokens para vetores de d_model dimensões
    # escala por sqrt(d_model) conforme o paper original (Vaswani et al., 2017)

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.scale     = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [batch, seq_len]  ->  saída: [batch, seq_len, d_model]
        return self.embedding(token_ids) * self.scale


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
