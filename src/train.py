import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import LEARNING_RATE, NUM_EPOCHS, PAD_TOKEN_ID
from .transformer import Transformer


def treinar(
    model: Transformer,
    dataloader: DataLoader,
    num_epochs: int = NUM_EPOCHS,
) -> list[float]:
    # CrossEntropyLoss com ignore_index=PAD: a rede não é penalizada por tokens de padding
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)

    # Otimizador Adam — o mesmo usado no paper original (Vaswani et al., 2017)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    historico_loss: list[float] = []
    total_batches = len(dataloader)

    print("\n" + "=" * 60)
    print("  Training Loop  (Forward  ->  Loss  ->  Backward  ->  Step)")
    print(f"  Épocas: {num_epochs}  |  Batches/época: {total_batches}")
    print("=" * 60)

    model.train()
    for epoch in range(1, num_epochs + 1):
        loss_total = 0.0

        for src, tgt_in, tgt_out in dataloader:
            # ── Forward pass ────────────────────────────────────────────────
            # logits: [batch, seq_tgt, vocab_size]
            logits = model(src, tgt_in)

            # CrossEntropyLoss espera [N, C] e [N]
            batch_size, seq_len, vocab_size = logits.shape
            loss = criterion(
                logits.view(batch_size * seq_len, vocab_size),
                tgt_out.view(batch_size * seq_len),
            )

            # ── Backward pass e atualização das matrizes W_Q, W_K, W_V, etc. ──
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_total += loss.item()

        loss_media = loss_total / total_batches
        historico_loss.append(loss_media)
        print(f"  Época {epoch:02d}/{num_epochs}  |  Loss: {loss_media:.4f}")

    reducao = historico_loss[0] - historico_loss[-1]
    print("=" * 60)
    print(f"  Convergencia: {historico_loss[0]:.4f} -> {historico_loss[-1]:.4f}  (queda: {reducao:.4f})")
    print("=" * 60)

    return historico_loss
