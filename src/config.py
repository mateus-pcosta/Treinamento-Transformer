# Hiperparâmetros e vocabulário do Transformer Completo

# Dimensões do modelo
D_MODEL: int = 64          # dimensão dos embeddings e das projeções internas
D_FF: int = 256            # expansão interna da FFN (4 × D_MODEL)
N_LAYERS: int = 2          # número de blocos empilhados (encoder e decoder)
MAX_STEPS: int = 15        # limite máximo do loop auto-regressivo
LAYER_NORM_EPS: float = 1e-6

# Frase de entrada (encoder) — toy sequence
SRC_SENTENCE: str = "thinking machines"

# Vocabulário compartilhado (encoder + decoder)
VOCAB: dict[str, int] = {
    "<PAD>":        0,
    "<START>":      1,
    "<EOS>":        2,
    "thinking":     3,
    "machines":     4,
    "pensando":     5,
    "maquinas":     6,
    "inteligentes": 7,
    "sao":          8,
    "as":           9,
    "do":           10,
    "futuro":       11,
}

ID_TO_WORD: dict[int, str] = {v: k for k, v in VOCAB.items()}
VOCAB_SIZE: int = len(VOCAB)

START_TOKEN_ID: int = VOCAB["<START>"]
EOS_TOKEN_ID: int   = VOCAB["<EOS>"]
PAD_TOKEN_ID: int   = VOCAB["<PAD>"]
