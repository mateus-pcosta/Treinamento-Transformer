import sys

import torch

from src.config import D_MODEL, D_FF, N_HEADS, N_LAYERS, MAX_SEQ_LEN, BATCH_SIZE, NUM_EPOCHS
from src.dataset import carregar_dados, criar_dataloader
from src.transformer import Transformer
from src.train import treinar
from src.inference import teste_overfitting

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    print("=" * 60)
    print("  Transformer Encoder-Decoder — Treinamento Fim-a-Fim")
    print("=" * 60)

    # ── Tarefa 1 e 2: Dataset + Tokenização ─────────────────────────────────
    pares, tokenizer, orig_para_compacto, compacto_para_orig, vocab_size = carregar_dados()

    dataloader = criar_dataloader(
        pares, tokenizer, orig_para_compacto, batch_size=BATCH_SIZE
    )

    # ── Tarefa 3: Instância do Transformer + Training Loop ───────────────────
    print(
        f"\n[Modelo] vocab={vocab_size}  d_model={D_MODEL}  "
        f"n_heads={N_HEADS}  n_layers={N_LAYERS}  d_ff={D_FF}"
    )
    model = Transformer(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        d_ff=D_FF,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Modelo] Parâmetros treináveis: {total_params:,}")

    historico_loss = treinar(model, dataloader, num_epochs=NUM_EPOCHS)

    # ── Tarefa 4: Prova de Fogo (Overfitting Test) ───────────────────────────
    teste_overfitting(
        model, pares, tokenizer,
        orig_para_compacto, compacto_para_orig,
        max_seq_len=MAX_SEQ_LEN,
    )


if __name__ == "__main__":
    main()
