# LLM from Scratch

A step-by-step PyTorch implementation of a GPT-style, decoder-only Large Language Model built from first principles—progressing from text tokenization and embeddings to causal multi-head self-attention, Transformer blocks, and the complete 124M-parameter GPT architecture.

## Project Structure

```text
llm_from_scratch/
├── tokenizing_text/
│   ├── the-verdict.txt                  # Sample text corpus ("The Verdict")
│   └── tokenizing-text.py               # BPE tokenization, sliding-window Dataset/DataLoader, and embeddings
├── attention_mechanism/
│   ├── simple-self-attention-without-trainable-weights.py
│   ├── self-attention-with-trainable-weights.py
│   ├── causal-attention.py
│   └── multi_head_attention.py
└── gpt-model-from-scratch/
    └── gpt-backbone.py                  # LayerNorm, GELU, FFN, TransformerBlock, GPTModel, and greedy generation
```

## Implemented Components

### 1. Tokenization & Embeddings (`tokenizing_text/`)
- **BPE Tokenization**: Uses `tiktoken` with the `"gpt2"` encoding (`vocab_size = 50,257`) to convert raw text into token IDs (alongside commented reference implementations of regex-based `SimpleTokenizerV1` and `SimpleTokenizerV2`).
- **Sliding-Window Data Loader**: `GPTDatasetV1` and `create_dataloader_v1` chunk tokenized text into overlapping `(input, target)` tensor pairs shifted by one token.
- **Input Embeddings**: Combines learned token embeddings with absolute positional embeddings to produce the tensor representation fed into the Transformer.

### 2. Attention Mechanisms (`attention_mechanism/`)
- **`simple-self-attention-without-trainable-weights.py`**: Computes unparameterized dot-product attention scores, normalizes them with softmax, and aggregates context vectors.
- **`self-attention-with-trainable-weights.py`**: Introduces trainable Query, Key, and Value projections (`SelfAttention_v1` with `nn.Parameter` and `SelfAttention_v2` with `nn.Linear`) and scaled dot-product attention ($1 / \sqrt{d_k}$).
- **`causal-attention.py`**: Adds an upper-triangular `-inf` mask (`CausalAttention`) to prevent attending to future tokens, along with attention dropout and batched tensor support.
- **`multi_head_attention.py`**: Implements both `MultiHeadAttentionWrapper` (stacking `CausalAttention` heads) and an efficient unified `MultiHeadAttention` module that splits QKV projections across `num_heads` and combines outputs via `out_proj`.

### 3. GPT Architecture & Text Generation (`gpt-model-from-scratch/`)
- **Configuration (`GPT_CONFIG_124M`)**:
  - `vocab_size`: `50257`
  - `context_length`: `1024`
  - `emb_dim`: `768`
  - `n_heads`: `12`
  - `n_layers`: `12`
  - `drop_rate`: `0.1`
  - `qkv_bias`: `False`
- **Core Building Blocks**:
  - `LayerNorm`: Trainable `scale` and `shift` parameters normalizing across the embedding dimension.
  - `GELU` & `FeedForward`: Approximate GELU activation inside a two-layer MLP expanding `emb_dim` by `4x` and projecting back.
  - `ExampleDeepNeuralNetwork`: Demonstrates how residual shortcut connections mitigate vanishing gradients.
  - `TransformerBlock`: Pre-LayerNorm decoder block combining `MultiHeadAttention` and `FeedForward` with dropout and residual connections.
- **Full Model & Decoding**:
  - `GPTModel`: Stacks token/positional embeddings, embedding dropout, 12 `TransformerBlock` layers, a final `LayerNorm`, and a linear output head (`out_head`).
  - `generate_text_simple`: Autoregressive greedy decoding loop (`argmax` over next-token probabilities, cropped to `context_size`).

## Getting Started

### Prerequisites
- Python 3.10+
- [PyTorch](https://pytorch.org/)
- [tiktoken](https://github.com/openai/tiktoken)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch tiktoken
```

> **Note:** `gpt-backbone.py` includes a commented-out plotting snippet that uses `matplotlib` if you choose to visualize `GELU` vs. `ReLU`.

### Running the Modules

Run all scripts from the repository root so relative data paths (`tokenizing_text/the-verdict.txt`) and package imports resolve correctly:

```bash
# 1. Tokenization, DataLoader, and token + positional embeddings
python tokenizing_text/tokenizing-text.py

# 2. Attention mechanism progression
python attention_mechanism/simple-self-attention-without-trainable-weights.py
python attention_mechanism/self-attention-with-trainable-weights.py
python attention_mechanism/causal-attention.py
python attention_mechanism/multi_head_attention.py

# 3. GPT-2 124M architecture and greedy text generation (untrained weights)
python gpt-model-from-scratch/gpt-backbone.py
```

## Current Status & Next Steps

- [x] Text tokenization, sliding-window `Dataset` / `DataLoader`, and embeddings
- [x] Self-attention, causal masking, and multi-head attention
- [x] GPT-2 124M backbone (`TransformerBlock`, `GPTModel`) and greedy text generation
- [ ] Pretraining loop (cross-entropy loss, optimizer, train/validation evaluation)
- [ ] Sampling strategies (temperature scaling, top-k sampling) and pretrained weight loading
