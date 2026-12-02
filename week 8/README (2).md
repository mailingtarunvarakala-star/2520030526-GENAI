# Week-8 – Scaled Dot-Product Attention and Multi-Head Attention

## Objective
The objective of this practical was to implement Scaled Dot-Product Attention and Multi-Head Attention from scratch using PyTorch.

## What I understood
- Attention helps a model focus on relevant information in an input sequence.
- Query (Q), Key (K) and Value (V) are the three main inputs to the attention calculation.
- Scaled Dot-Product Attention calculates Query-Key similarity, scales the scores, applies Softmax and combines the weights with Value.
- Causal masking prevents a position from attending to future positions.
- Multi-Head Attention performs attention using multiple heads in parallel and combines their outputs.

## Main formula
```text
Attention(Q, K, V) = Softmax((Q × K^T) / sqrt(d_k)) × V
```

## What I worked on
I implemented the practical in `main.py` using PyTorch:
- `scaled_dot_product_attention()` calculates attention scores, applies scaling, optionally applies a causal mask, applies Softmax and returns the output and attention weights.
- `MultiHeadAttention` creates linear layers for Query, Key and Value, splits them into multiple heads, applies attention, combines the heads and performs a final output projection.

The example uses Query, Key and Value tensors with shape `[1, 3, 4]`. The Multi-Head Attention example uses embedding dimension 8 and 2 heads.

## Expected output shapes
- Query, Key and Value: `[1, 3, 4]`
- Scaled attention output: `[1, 3, 4]`
- Input embeddings: `[1, 3, 8]`
- Attention weights: `[1, 2, 3, 3]`
- Multi-Head Attention output: `[1, 3, 8]`

Tensor values can change because the practical uses randomly generated input tensors.

## Files
- `main.py` – PyTorch implementation and demonstration.
- `requirements.txt` – contains `torch`.

## How to run
```bash
python -m pip install -r requirements.txt
python main.py
```

## What I learned
I learned how attention scores are calculated, why scaling and Softmax are used, how causal masking works and how multiple attention heads are combined in a Transformer-style attention mechanism.
