# Transformer Encoder-Decoder — Treinamento Fim-a-Fim

Implementação completa da arquitetura Encoder-Decoder do Transformer com pipeline de treinamento real usando PyTorch e Hugging Face.

## Estrutura

```
src/
  config.py      → hiperparâmetros do modelo e do treinamento
  attention.py   → scaled_dot_product_attention, MultiHeadAttention, máscara causal
  ffn.py         → FeedForward (nn.Module)
  layers.py      → EmbeddingTable (nn.Embedding escalado), positional_encoding
  encoder.py     → EncoderBlock, TransformerEncoder (nn.Module)
  decoder.py     → DecoderBlock, TransformerDecoder (nn.Module)
  transformer.py → Transformer completo: forward() para treino, encode/decode_step para inferência
  dataset.py     → carregamento do Hugging Face, tokenização compacta, DataLoader
  train.py       → training loop com CrossEntropyLoss e Adam
  inference.py   → loop auto-regressivo e overfitting test
main.py          → orquestra Tarefa 1→4
```

## Como executar

```bash
pip install -r requirements.txt
python main.py
```

## Fluxo do modelo

### Encoder
```
src (IDs) → EmbeddingTable + PE → [MultiHeadSelfAttn → Add&Norm → FFN → Add&Norm] × N → Z
```

### Decoder (treinamento — teacher forcing)
```
tgt_in (IDs deslocados) → Embedding + PE →
  [MaskedSelfAttn → Add&Norm → CrossAttn(Z) → Add&Norm → FFN → Add&Norm] × N →
  Linear → logits [batch, seq, vocab_size]
```

### Decoder (inferência — loop auto-regressivo)
```
encoder_out = encode(src)
tokens = [<START>]
while True:
    logits = decode_step(tokens, encoder_out)   # [vocab_size]
    next   = argmax(logits)
    tokens.append(next)
    if next == <EOS>: break
```

## Decisões de implementação

- **MultiHeadAttention**: projeções `W_Q`, `W_K`, `W_V`, `W_O` como `nn.Linear` — cobre self-attention e cross-attention com a mesma classe.
- **Vocabulário compacto**: o tokenizador `bert-base-multilingual-cased` é usado para codificar os pares en↔de; apenas os IDs presentes no subset de 1.000 frases são mantidos (IDs 0/1/2 reservados para PAD/START/EOS).
- **Teacher forcing**: durante o treino, o decoder recebe `tgt_in = [START, tok1…tokN]` e compara com `tgt_out = [tok1…tokN, EOS]`.
- **CrossEntropyLoss com ignore_index=0**: tokens de padding não penalizam a rede.
- **Adam**: otimizador conforme o paper original (Vaswani et al., 2017), `lr=1e-4`.
- **Overfitting test**: técnica clássica de debugging — força o modelo a memorizar uma única frase do treino para provar que os gradientes fluem corretamente.

## Ferramentas utilizadas

| Ferramenta | Uso |
|---|---|
| `datasets` (Hugging Face) | Carregamento do dataset `bentrevett/multi30k` |
| `transformers` (Hugging Face) | Tokenizador `bert-base-multilingual-cased` |
| `torch` (PyTorch) | Arquitetura do modelo, autograd, Adam |
