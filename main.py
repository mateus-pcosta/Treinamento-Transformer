import sys
import torch

from src.config import (
    D_MODEL, D_FF, N_LAYERS,
    VOCAB, ID_TO_WORD,
    START_TOKEN_ID, EOS_TOKEN_ID,
    SRC_SENTENCE, MAX_STEPS,
)
from src.transformer import Transformer

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    print("=" * 60)
    print("  Transformer Completo - Inferencia Auto-Regressiva")
    print("  (PyTorch - from scratch)")
    print("=" * 60)

    # instancia o modelo com pesos aleatorios (sem treinamento - toy demo)
    transformer = Transformer(d_model=D_MODEL, d_ff=D_FF, n_layers=N_LAYERS)

    # encoder: processa a frase "Thinking Machines"
    print(f'\n[Encoder] Frase de entrada: "{SRC_SENTENCE}"\n')
    src_tokens = SRC_SENTENCE.lower().split()
    src_ids    = [VOCAB[t] for t in src_tokens if t in VOCAB]
    print(f"  Tokens: {src_tokens}  ->  IDs: {src_ids}\n")

    encoder_out = transformer.encode(src_ids)

    # decoder: loop auto-regressivo
    print("\n[Decoder] Iniciando com token <START>")
    print("[Decoder] Loop auto-regressivo:\n")

    decoder_ids: list[int] = [START_TOKEN_ID]
    generated: list[str]   = ["<START>"]

    step = 0
    while step < MAX_STEPS:
        step += 1

        # forward completo do decoder com o historico atual
        probs = transformer.decode(decoder_ids, encoder_out)

        # greedy decoding: escolhe o token com maior probabilidade
        next_id    = int(torch.argmax(probs).item())
        next_token = ID_TO_WORD.get(next_id, f"<UNK:{next_id}>")

        print(
            f"  passo {step:2d} | "
            f"argmax={next_id:3d} | "
            f"prob={probs[next_id]:.4f} | "
            f"token='{next_token}'"
        )

        decoder_ids.append(next_id)
        generated.append(next_token)

        # criterio de parada: token <EOS>
        if next_id == EOS_TOKEN_ID:
            print(f"\n[STOP] Token '<EOS>' detectado no passo {step}.")
            break
    else:
        print(f"\n[STOP] Limite de {MAX_STEPS} passos atingido.")


    output_tokens = [t for t in generated if t not in ("<START>", "<EOS>")]
    print(f"\n[Resultado]")
    print(f"  Sequencia gerada: {generated}")
    print(f'  Texto de saida  : "{" ".join(output_tokens)}"')
    print("\n" + "=" * 60)
    print("  Pipeline concluido com sucesso.")
    print("=" * 60)


if __name__ == "__main__":
    main()
