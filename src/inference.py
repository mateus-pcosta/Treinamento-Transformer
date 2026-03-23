import torch

from .config import START_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID, MAX_STEPS
from .dataset import _encode_compacto, _pad
from .transformer import Transformer


def decodificar_autoRegressivo(
    model: Transformer,
    src: torch.Tensor,              # [1, seq_src]
    compacto_para_orig: dict[int, int],
    tokenizer,
    max_steps: int = MAX_STEPS,
) -> str:
    # loop auto-regressivo: gera um token por passo até <EOS> ou max_steps
    model.eval()
    with torch.no_grad():
        encoder_out = model.encode(src)  # [1, seq_src, d_model]

        tokens_gerados: list[int] = [START_TOKEN_ID]

        for passo in range(max_steps):
            tgt    = torch.tensor([tokens_gerados], dtype=torch.long)
            logits = model.decode_step(tgt, encoder_out)   # [vocab_size]
            next_id = int(torch.argmax(logits).item())

            tokens_gerados.append(next_id)

            if next_id == EOS_TOKEN_ID:
                break

    # remove tokens especiais e converte IDs compactos -> IDs BERT -> texto
    ids_conteudo = [
        t for t in tokens_gerados
        if t not in (START_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID)
    ]
    ids_bert = [compacto_para_orig[i] for i in ids_conteudo if i in compacto_para_orig]
    return tokenizer.decode(ids_bert, skip_special_tokens=True)


def teste_overfitting(
    model: Transformer,
    pares: list[tuple[str, str]],
    tokenizer,
    orig_para_compacto: dict[int, int],
    compacto_para_orig: dict[int, int],
    max_seq_len: int,
) -> None:
    # verifica se o modelo memorizou uma frase do conjunto de treino (prova de fogo)
    print("\n" + "=" * 60)
    print("  Prova de Fogo: Overfitting Test")
    print("=" * 60)

    src_txt, tgt_esperado = pares[0]
    print(f"  Entrada  (EN): {src_txt}")
    print(f"  Esperado (DE): {tgt_esperado}")

    src_ids = _encode_compacto(src_txt, tokenizer, orig_para_compacto, max_seq_len)
    src_ids = _pad(src_ids, max_seq_len)
    src     = torch.tensor([src_ids], dtype=torch.long)

    traducao = decodificar_autoRegressivo(model, src, compacto_para_orig, tokenizer)
    print(f"  Gerado   (DE): {traducao}")
    print("=" * 60)
