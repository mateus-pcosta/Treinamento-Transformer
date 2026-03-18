# O Transformer Completo "From Scratch"

Implementação da arquitetura completa Encoder-Decoder do Transformer usando PyTorch puro (sem APIs de alto nível como `nn.MultiheadAttention`).

## Estrutura

```
src/
  config.py       → hiperparâmetros e vocabulário
  attention.py    → scaled_dot_product_attention, SelfAttention, CrossAttention, máscara causal
  ffn.py          → FeedForward, layer_norm
  layers.py       → EmbeddingTable, positional_encoding
  encoder.py      → EncoderBlock, TransformerEncoder
  decoder.py      → DecoderBlock, TransformerDecoder
  transformer.py  → Transformer (Encoder + Decoder integrados)
main.py           → inferência auto-regressiva com "Thinking Machines"
```

## Como executar

```bash
pip install -r requirements.txt
python main.py
```

## Fluxo da arquitetura

### Encoder
```
X (embedding + PE) → [SelfAttention → Add&Norm → FFN → Add&Norm] × N → Z
```

### Decoder
```
Y (embedding + PE) → [MaskedSelfAttention → Add&Norm → CrossAttention → Add&Norm → FFN → Add&Norm] × N → Linear → Softmax → probs
```

### Loop Auto-Regressivo
```
encoder_out = encode("thinking machines")
decoder_input = [<START>]
while True:
    probs = decode(decoder_input, encoder_out)
    next_token = argmax(probs)
    decoder_input.append(next_token)
    if next_token == <EOS>: break
```

## Decisões de implementação

- **scaled_dot_product_attention(Q, K, V, mask)**: escala por `sqrt(d_k)` evita que o produto escalar cresça e sature o softmax.
- **Máscara causal**: triangular superior com `-inf`; após o softmax, esses valores viram 0 exato — o token i nunca enxerga j > i.
- **CrossAttention**: Q vem do decoder (o que foi gerado até agora), K e V vêm do encoder (memória da entrada). Sem máscara causal.
- **Add & Norm**: `LayerNorm(x + Sublayer(x))` — a conexão residual preserva o gradiente; a LayerNorm estabiliza a escala dos ativações.
- **FFN**: expansão `d_model → d_ff` (×4) com ReLU seguida de projeção `d_ff → d_model`. Captura não-linearidades por token independentemente.
- **Positional Encoding**: sinusoidal (`sin`/`cos`) conforme Vaswani et al. (2017) — injetado na entrada do encoder e do decoder.
- **Greedy decoding**: a cada passo, escolhe `argmax(softmax(logits))`. O loop termina ao gerar `<EOS>` ou atingir o limite de passos.
