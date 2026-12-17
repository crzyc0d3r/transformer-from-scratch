# A Transformer from scratch

Build and train the encoder-decoder Transformer from *Attention Is All You Need* (Vaswani et al., 2017) in PyTorch. A synthetic English-to-Spanish translation task lets you trace a sentence from tokenization through attention and greedy decoding on a laptop CPU.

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
| Scaled dot-product attention | $`\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V`$ | `transformer/attention.py` |
| Multi-head attention | run $`h`$ attention heads on $`h`$ learned projections, concatenate, project | `transformer/attention.py` |
| Position-wise feed-forward | $`\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2`$ (Linear → ReLU → Linear) | `transformer/feed_forward.py` |
| Positional encoding | $`\mathrm{PE}(p,2i)=\sin(p/10000^{2i/d})`$<br>$`\mathrm{PE}(p,2i+1)=\cos(p/10000^{2i/d})`$ | `transformer/positional_encoding.py` |
| Residual + LayerNorm | $`x^\prime=\mathrm{LayerNorm}(x+\mathrm{Dropout}(\mathrm{SubLayer}(x)))`$ around every sub-layer | `transformer/layers.py` |
| Causal mask | position $`t`$ may attend only to positions $`j\le t`$ | `transformer/model.py` |
| Teacher forcing / shift right | decoder input `full_tgt[:, :-1]`, labels `full_tgt[:, 1:]`. The full sequence includes `<start>` and `<end>`. | `data.py`, `train.py` |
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

![A Transformer from scratch · Architecture and data flow](docs/architecture.svg)

Training vs. inference data flow (⟨start⟩ / ⟨end⟩ are the special tokens):

![The transformer learns all target positions in parallel and translates one token at a time.](docs/sequence.svg)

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
