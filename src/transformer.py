import torch
import torch.nn as nn

from .config import D_MODEL, D_FF, N_HEADS, N_LAYERS
from .layers import EmbeddingTable, positional_encoding
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder


class Transformer(nn.Module):
    # arquitetura Encoder-Decoder completa com suporte a treinamento e inferência

    def __init__(
        self,
        vocab_size: int,
        d_model:    int = D_MODEL,
        d_ff:       int = D_FF,
        n_heads:    int = N_HEADS,
        n_layers:   int = N_LAYERS,
    ) -> None:
        super().__init__()
        self.d_model   = d_model
        self.embedding = EmbeddingTable(vocab_size, d_model)
        self.encoder   = TransformerEncoder(d_model, d_ff, n_heads, n_layers)
        self.decoder   = TransformerDecoder(d_model, d_ff, n_heads, n_layers, vocab_size)

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        # embedding escalado + positional encoding
        X  = self.embedding(token_ids)
        pe = positional_encoding(X.shape[1], self.d_model).to(X.device)
        return X + pe

    def forward(
        self,
        src: torch.Tensor,  # [batch, seq_src]  — língua de entrada
        tgt: torch.Tensor,  # [batch, seq_tgt]  — língua destino deslocada à direita (começa com START)
    ) -> torch.Tensor:
        # retorna logits [batch, seq_tgt, vocab_size] para o training loop
        encoder_out = self.encoder(self._embed(src))
        logits      = self.decoder(self._embed(tgt), encoder_out, return_all_logits=True)
        return logits

    # ── métodos auxiliares para o loop auto-regressivo ──────────────────────

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        # processa a frase de entrada e retorna a memória do encoder
        return self.encoder(self._embed(src))

    def decode_step(
        self,
        tgt: torch.Tensor,          # [1, seq_tgt_atual]
        encoder_out: torch.Tensor,  # [1, seq_src, d_model]
    ) -> torch.Tensor:
        # retorna logits [vocab_size] apenas para o próximo token
        logits = self.decoder(self._embed(tgt), encoder_out, return_all_logits=False)
        return logits.squeeze(0)
