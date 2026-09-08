# transformer-from-scratch

A clean, educational PyTorch implementation of the original encoder-decoder
Transformer from *Attention Is All You Need* (Vaswani et al., 2017), built
piece by piece — scaled dot-product attention, multi-head attention, the
position-wise feed-forward network, sinusoidal positional encoding, encoder and
decoder layers, masking, teacher-forced training and autoregressive greedy
decoding — and trained end to end on a toy English → Spanish translation task
that fits on a laptop CPU in under ten seconds.

No `nn.Transformer`, no `nn.MultiheadAttention`: every component is written
out so the code can be read top to bottom next to the paper.

## What it does and why

The Transformer replaced recurrence with attention: every position in a
sequence can look at every other position in one step, which makes training
parallel and lets the model capture long-range dependencies directly. The
architecture has two halves:

- the **encoder** turns the source sentence (English) into one contextual
  vector per token, using `N` identical blocks of *self-attention + feed-forward*;
- the **decoder** generates the target sentence (Spanish) one token at a time,
  using `N` blocks of *masked self-attention + encoder-decoder attention +
  feed-forward*.

Inside every block the key ideas are:

| Idea | Formula / rule | Where |
| --- | --- | --- |
| Scaled dot-product attention | `Attention(Q,K,V) = softmax(QKᵀ / √d_k) V` | `transformer/attention.py` |
| Multi-head attention | run `h` attentions on `h` learned projections, concatenate, project | `transformer/attention.py` |
| Position-wise feed-forward | `FFN(x) = max(0, xW₁ + b₁)W₂ + b₂` (Linear → ReLU → Linear) | `transformer/feed_forward.py` |
| Positional encoding | `PE(pos,2i) = sin(pos/10000^(2i/d))`, `PE(pos,2i+1) = cos(…)` | `transformer/positional_encoding.py` |
| Residual + LayerNorm | `x = LayerNorm(x + Dropout(SubLayer(x)))` around every sub-layer | `transformer/layers.py` |
| Causal mask | position `t` may only attend to positions `≤ t` | `transformer/model.py` |
| Teacher forcing / shift right | decoder input `<start> + target[:-1]`, labels `target[1:] + <end>` | `data.py`, `train.py` |
| Autoregressive inference | encoder once, decoder repeatedly on its own output | `translate.py` |

The dataset is deliberately synthetic: a small `subject verb object [adverb]`
grammar with a fixed word-by-word translation table plus a few idiomatic
phrases (≈1 400 unique pairs, 46-word vocabularies). It is big enough that the
model must learn agreement and word order rather than memorise, and small
enough that a 176k-parameter Transformer reaches 100 % validation token
accuracy in about 20 epochs / 8 seconds on CPU. Point `load_pairs()` in
`data.py` at any real parallel corpus and nothing else needs to change.

## Code map

```
transformer-from-scratch/
├── transformer/                  the model, one concept per file
│   ├── attention.py              scaled_dot_product_attention(); MultiHeadAttention
│   │                             (split heads → attention → concat → W_o)
│   ├── feed_forward.py           PositionWiseFeedForward (Linear → ReLU → Linear)
│   ├── positional_encoding.py    PositionalEncoding (sinusoidal table, registered buffer)
│   ├── layers.py                 EncoderLayer (2 sub-layers), DecoderLayer (3 sub-layers),
│   │                             each wrapped in residual + LayerNorm
│   ├── model.py                  Encoder / Decoder stacks, make_pad_mask, make_causal_mask,
│   │                             Transformer (forward for training, encode/decode for inference)
│   └── __init__.py               re-exports
├── data.py                       toy EN→ES grammar, Vocab (<pad> <start> <end> <unk>),
│                                 make_batch() — produces the shifted-right decoder input
├── train.py                      teacher-forced training loop, cross-entropy ignoring <pad>,
│                                 label smoothing, Adam (+ optional Noam warmup schedule),
│                                 saves checkpoints/model.pt
├── translate.py                  load checkpoint, greedy autoregressive decoding,
│                                 --trace prints every decoder step with top-3 candidates
├── tests/
│   ├── test_components.py        attention math, masks, PE formula, causality of the full model
│   └── test_data_and_training.py shift-right correctness, vocab round-trip, training smoke test
├── requirements.txt
└── .gitignore
```

How the pieces fit: `data.py` turns sentence pairs into `(src, tgt_in, tgt_out)`
tensors; `train.py` feeds `src` and `tgt_in` through `Transformer.forward`,
which builds the masks, runs the encoder stack, runs the decoder stack against
the encoder memory and projects to vocabulary logits; the loss compares those
logits with `tgt_out`. `translate.py` reuses the same model but calls
`encode()` once and `decode()` in a loop.

## Architecture

```mermaid
flowchart LR
    subgraph ENC[Encoder × N]
        direction TB
        E1["Input embedding × √d_model<br/>+ positional encoding"] --> E2["Multi-head<br/>self-attention"]
        E2 --> E3["Add + LayerNorm"]
        E3 --> E4["Position-wise FFN"]
        E4 --> E5["Add + LayerNorm"]
    end
    subgraph DEC[Decoder × N]
        direction TB
        D1["Output embedding, shifted right<br/>+ positional encoding"] --> D2["Masked multi-head<br/>self-attention"]
        D2 --> D3["Add + LayerNorm"]
        D3 --> D4["Encoder-decoder<br/>attention"]
        D4 --> D5["Add + LayerNorm"]
        D5 --> D6["Position-wise FFN"]
        D6 --> D7["Add + LayerNorm"]
    end
    SRC[English tokens] --> E1
    TGT["Spanish tokens, shifted right:<br/>⟨start⟩ + target without its last token"] --> D1
    E5 -- K, V --> D4
    D7 --> LIN["Linear → softmax<br/>over Spanish vocab"]
    LIN --> OUT[next-token logits]
```

Training vs. inference data flow (⟨start⟩ / ⟨end⟩ are the special tokens):

```mermaid
sequenceDiagram
    participant D as data.py
    participant M as Transformer
    participant L as loss
    Note over D,L: training (one parallel pass, teacher forcing)
    D->>M: src = "hello my friend"
    D->>M: tgt_in = ⟨start⟩ hola mi amigo
    M->>L: logits for all 4 positions
    D->>L: tgt_out = hola mi amigo ⟨end⟩
    Note over D,L: inference (translate.py, autoregressive)
    D->>M: encode(src) → memory (once)
    M->>M: decode(⟨start⟩) → hola
    M->>M: decode(⟨start⟩ hola) → mi
    M->>M: decode(⟨start⟩ hola mi) → amigo
    M->>M: decode(⟨start⟩ hola mi amigo) → ⟨end⟩ (stop)
```

## Run it

```bash
pip install -r requirements.txt

# 1. train (defaults: d_model=64, N=2, 4 heads, d_ff=128, 20 epochs, ~8 s on CPU)
python train.py
#    paper-style learning-rate schedule instead of a constant rate:
python train.py --schedule noam --warmup 400 --epochs 30

# 2. translate
python translate.py "hello my friend"
python translate.py "the cat drinks milk at night" --trace   # show every decoding step
python translate.py --interactive

# 3. tests
pytest -q
```

Sample output of `--trace`:

```
  step 1: decoder(<start>) -> 'hola'   [top-3: hola 0.97, maestro 0.00, niño 0.00]
  step 2: decoder(<start> hola) -> 'mi'   [top-3: mi 0.93, una 0.00, hola 0.00]
  step 3: decoder(<start> hola mi) -> 'amigo'   [top-3: amigo 0.94, hola 0.00, casa 0.00]
  step 4: decoder(<start> hola mi amigo) -> '<end>'   [top-3: <end> 0.94, ahora 0.00, niño 0.00]
'hello my friend' -> 'hola mi amigo'
```

## Scaling up

The defaults are tiny so the whole thing runs anywhere. The paper's base model
is `--d-model 512 --layers 6 --heads 8 --d-ff 2048` with dropout 0.1, the Noam
schedule with 4 000 warmup steps, and label smoothing 0.1 — all of which are
exposed as flags; only the dataset (and a subword tokenizer) would need to be
swapped for a real translation run.

## References

- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 — https://arxiv.org/abs/1706.03762
- The Annotated Transformer (Harvard NLP), a line-by-line companion to the paper — https://nlp.seas.harvard.edu/annotated-transformer/
