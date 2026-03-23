# Hiperparâmetros do Transformer (Treinamento Fim-a-Fim)

# Dimensões do modelo (ajustadas para treinamento em CPU / Colab gratuito)
D_MODEL: int        = 128
N_HEADS: int        = 4           # d_k = D_MODEL // N_HEADS = 32
D_FF: int           = 512         # 4 × D_MODEL
N_LAYERS: int       = 2
MAX_SEQ_LEN: int    = 64
LAYER_NORM_EPS: float = 1e-6

# Tokens especiais (fixos no vocabulário compacto)
PAD_TOKEN_ID:   int = 0
START_TOKEN_ID: int = 1
EOS_TOKEN_ID:   int = 2

# Treinamento
BATCH_SIZE:        int   = 16
NUM_EPOCHS:        int   = 15
LEARNING_RATE:     float = 1e-4
MAX_TRAIN_SAMPLES: int   = 1000

# Inferência auto-regressiva
MAX_STEPS: int = 50
