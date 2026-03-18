import torch

from .config import D_MODEL, D_FF, N_LAYERS, VOCAB_SIZE
from .layers import EmbeddingTable, positional_encoding
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder


class Transformer:
    # arquitetura Encoder-Decoder completa
    def __init__(
        self,
        d_model: int    = D_MODEL,
        d_ff: int       = D_FF,
        vocab_size: int = VOCAB_SIZE,
        n_layers: int   = N_LAYERS,
    ) -> None:
        self.d_model   = d_model
        self.embedding = EmbeddingTable(vocab_size, d_model, seed=42)
        self.encoder   = TransformerEncoder(d_model, d_ff, n_layers)
        self.decoder   = TransformerDecoder(d_model, d_ff, vocab_size, n_layers)

    def encode(self, src_ids: list[int]) -> torch.Tensor:
        # embedding + positional encoding → encoder -> Z [1, seq_src, d_model]
        X  = self.embedding.lookup(src_ids)
        pe = positional_encoding(X.shape[1], self.d_model)
        X  = X + pe
        return self.encoder.forward(X)

    def decode(
        self,
        tgt_ids: list[int],
        encoder_out: torch.Tensor,
    ) -> torch.Tensor:
        # embedding + positional encoding → decoder -> probs [vocab_size]
        Y  = self.embedding.lookup(tgt_ids)
        pe = positional_encoding(Y.shape[1], self.d_model)
        Y  = Y + pe
        return self.decoder.forward(Y, encoder_out)
