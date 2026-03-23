from datasets import load_dataset
from transformers import AutoTokenizer
import torch
from torch.utils.data import Dataset, DataLoader

from .config import (
    PAD_TOKEN_ID, START_TOKEN_ID, EOS_TOKEN_ID,
    MAX_SEQ_LEN, BATCH_SIZE, MAX_TRAIN_SAMPLES,
)

TOKENIZER_NAME = "bert-base-multilingual-cased"


def carregar_dados(num_amostras: int = MAX_TRAIN_SAMPLES):
    # carrega o dataset e constrói um vocabulário compacto a partir das frases do subset
    print(f"[Dataset] Carregando bentrevett/multi30k ({num_amostras} amostras)...")
    try:
        ds = load_dataset("bentrevett/multi30k", split="train")
        pares = [(ex["en"], ex["de"]) for ex in ds.select(range(min(num_amostras, len(ds))))]
    except Exception:
        print("[Dataset] Falha no multi30k, tentando Helsinki-NLP/opus_books (en-de)...")
        ds = load_dataset("Helsinki-NLP/opus_books", "en-de", split="train")
        pares = [
            (ex["translation"]["en"], ex["translation"]["de"])
            for ex in ds.select(range(min(num_amostras, len(ds))))
        ]

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"[Dataset] Tokenizador '{TOKENIZER_NAME}' carregado.")

    # coleta todos os IDs de tokens presentes nas frases do subset
    ids_originais: set[int] = set()
    for src, tgt in pares:
        ids_originais.update(tokenizer.encode(src, add_special_tokens=False))
        ids_originais.update(tokenizer.encode(tgt, add_special_tokens=False))

    # mapeamento compacto: id_original -> id_compacto (3, 4, 5, ...)
    # IDs 0 / 1 / 2 são reservados: PAD / START / EOS
    ids_ordenados = sorted(ids_originais)
    orig_para_compacto: dict[int, int] = {
        orig_id: (idx + 3) for idx, orig_id in enumerate(ids_ordenados)
    }
    compacto_para_orig: dict[int, int] = {v: k for k, v in orig_para_compacto.items()}

    vocab_size = len(orig_para_compacto) + 3  # +3 pelos tokens especiais
    print(f"[Dataset] Vocabulário compacto: {vocab_size} tokens ({len(pares)} pares de treino).")

    return pares, tokenizer, orig_para_compacto, compacto_para_orig, vocab_size


def _encode_compacto(
    texto: str,
    tokenizer,
    orig_para_compacto: dict[int, int],
    max_len: int,
) -> list[int]:
    ids = tokenizer.encode(texto, add_special_tokens=False)[:max_len]
    return [orig_para_compacto.get(i, PAD_TOKEN_ID) for i in ids]


def _pad(ids: list[int], comprimento: int) -> list[int]:
    return ids + [PAD_TOKEN_ID] * (comprimento - len(ids))


class ParesTraducao(Dataset):
    # cada item retorna:
    #   src     : [MAX_SEQ_LEN]  — frase de entrada (inglês) com padding
    #   tgt_in  : [MAX_SEQ_LEN]  — frase destino deslocada à direita (começa com START)
    #   tgt_out : [MAX_SEQ_LEN]  — rótulos esperados (termina com EOS)

    def __init__(
        self,
        pares: list[tuple[str, str]],
        tokenizer,
        orig_para_compacto: dict[int, int],
        max_len: int = MAX_SEQ_LEN,
    ) -> None:
        self.exemplos: list[tuple[list[int], list[int], list[int]]] = []

        for src_txt, tgt_txt in pares:
            src_ids = _encode_compacto(src_txt, tokenizer, orig_para_compacto, max_len)
            tgt_ids = _encode_compacto(tgt_txt, tokenizer, orig_para_compacto, max_len - 2)

            # adiciona tokens especiais de início e fim na frase de destino
            tgt_full = [START_TOKEN_ID] + tgt_ids + [EOS_TOKEN_ID]
            tgt_in   = tgt_full[:-1]  # [START, tok1, ..., tok_n]        — entrada do Decoder
            tgt_out  = tgt_full[1:]   # [tok1,  ..., tok_n, EOS]         — rótulo esperado

            self.exemplos.append((
                _pad(src_ids, max_len),
                _pad(tgt_in,  max_len),
                _pad(tgt_out, max_len),
            ))

    def __len__(self) -> int:
        return len(self.exemplos)

    def __getitem__(self, idx: int):
        src, tgt_in, tgt_out = self.exemplos[idx]
        return (
            torch.tensor(src,     dtype=torch.long),
            torch.tensor(tgt_in,  dtype=torch.long),
            torch.tensor(tgt_out, dtype=torch.long),
        )


def criar_dataloader(
    pares: list[tuple[str, str]],
    tokenizer,
    orig_para_compacto: dict[int, int],
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    dataset = ParesTraducao(pares, tokenizer, orig_para_compacto)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
