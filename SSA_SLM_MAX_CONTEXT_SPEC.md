# SSA SLM Max-Context Spec

**Date:** 2026-05-05  
**Prepared by:** Neo  
**Goal:** Build a small language model with a SubQ-style sparse self-attention architecture optimized for the largest practical context window.

---

## 1) Decision

We are **not** trying to clone SubQ's unpublished internals.
We **are** building a credible open implementation of the same architectural direction:

- fully sparse / sub-quadratic attention stack
- hierarchical long-range routing
- strong long-context retrieval and copy behavior
- SLM-sized model with aggressive context scaling

---

## 2) Product Target

### Primary target
- **Model size:** ~1B params
- **Native context target:** **256K**
- **Stretch target:** **1M**
- **Domain focus:** code, docs, structured text, repo-scale reasoning

### Why 1B / 256K → 1M
This is the best balance of:
- trainability
- experimentation speed
- realistic sparse-kernel work
- usable inference cost
- enough capacity to benefit from very long context

Trying to jump straight to 4M–12M in an open build is a systems-research problem, not a first implementation target.

---

## 3) Architecture Overview

### Core idea
Use a **hierarchical sparse transformer** where each token can access:
1. a **local sliding window**
2. **summary tokens** for its block
3. a **global memory bank**
4. a small number of **routed distant blocks**
5. occasional **broader sparse mixer layers**

This keeps token-to-token connectivity useful without paying dense O(n^2) cost.

---

## 4) Model Spec (recommended v1)

### Backbone
- **Parameters:** ~1.0B
- **Layers:** 24
- **Hidden size (`d_model`):** 2048
- **FFN:** SwiGLU, expansion 4x
- **Norm:** RMSNorm
- **Attention heads:** 16 query heads
- **KV heads:** 4 (**GQA**)
- **Head dim:** 128
- **Vocab:** 50K–100K
- **Positional scheme:** RoPE + long-context scaling (YaRN or equivalent)
- **Causal decoder-only** transformer

### Rough parameter sanity
This lands in the right range for a serious SLM while keeping inference tractable.

---

## 5) Sparse Attention Design

### Sequence partitioning
- **Block size:** 128 tokens
- Each block gets:
  - **2 summary tokens**
  - access to shared global memory tokens

### Global memory
- **64 learned memory tokens** available across the sequence
- Used as long-range aggregation / broadcast channels

### Local pattern (most layers)
For each token:
- attend to **local sliding window = 1024 tokens**
- attend to **its own block summaries**
- attend to **adjacent block summaries**
- attend to **global memory tokens**
- attend to **top-k distant blocks** selected by summary routing

### Routed distant access
Per block:
- compute relevance scores against block summaries
- select **top 4–8 distant blocks**
- token attention can read those selected remote summaries or selected remote token ranges

### Mixer layers
Every **6th layer**:
- use a broader sparse attention pattern over:
  - all block summaries
  - global memory tokens
  - routed distant blocks

This prevents locality traps and helps cross-document reasoning.

---

## 6) Complexity Goal

We want practical scaling closer to:
- **O(n * w)** for local windows
- plus routing / summary overhead closer to **O(n log n)** or near-linear in practice

Where:
- `n` = sequence length
- `w` = local window size

The whole point is to avoid dense all-to-all attention.

---

## 7) Context Window Strategy

### Phase A — stability
- 8K → 32K
- prove training stability and mask correctness

### Phase B — practical long context
- 64K → 128K
- validate retrieval, copy, and lost-in-the-middle behavior

### Phase C — target native range
- **256K native**
- this is the first serious milestone

### Phase D — stretch
- **512K → 1M**
- requires mature sparse kernels, KV handling, and curriculum

---

## 8) Training Curriculum

### Curriculum schedule
Train context length progressively:
1. 4K
2. 8K
3. 16K
4. 32K
5. 64K
6. 128K
7. 256K
8. optional 512K / 1M continuation

Do **not** train from day one at max context.

### Data mix
Recommended training mixture:
- **40% natural text/code/doc corpora**
- **20% long-document QA / retrieval tasks**
- **20% exact copy / span recall / needle tasks**
- **10% multi-hop cross-block reasoning**
- **10% synthetic long-context stress tasks**

### Long-context objectives
Must explicitly train for:
- needle-in-a-haystack retrieval
- exact copy from distant positions
- book/report/code dependency tracing
- middle-position robustness
- cross-file grounding
- summarization over very long inputs

---

## 9) Inference Design

### Must-have serving choices
- **GQA** for smaller KV cache
- **paged KV cache**
- optional **KV quantization** for older segments
- block-aware sparse mask generation

### Important note
Huge context is not solved by training alone.
If KV cache and sparse kernels are weak, the model will still be too expensive to serve.

---

## 10) Implementation Roadmap

### Milestone 1 — architecture prototype
Build in PyTorch:
- sparse causal attention module
- local window mask
- block summary path
- global memory tokens
- periodic sparse mixer layer

**Target:** correct forward pass + unit tests at 8K–32K

### Milestone 2 — small validation model
- 100M–300M parameter test model
- run synthetic long-context tasks
- compare against dense baseline

**Goal:** verify sparse pattern actually works before scaling to 1B

### Milestone 3 — 1B training candidate
- lock architecture
- start 64K → 128K curriculum
- benchmark retrieval/copy/latency/memory

### Milestone 4 — 256K native model
- optimize masks/kernels
- train/eval at 256K
- harden inference stack

### Milestone 5 — 1M stretch experiment
- continue curriculum
- add KV compression / old-block compaction if needed
- measure degradation and economics

---

## 11) Recommended Stack

### Research / training
- **PyTorch**
- custom sparse attention module
- Triton or custom kernels later
- bf16 training
- FSDP / ZeRO when scaling

### Evaluation
Bench at each stage on:
- needle retrieval
- exact copy
- long-range QA
- repo-level code reasoning
- latency / memory / throughput

### Serving
Eventually migrate to a stack that can support:
- paged attention
- custom sparse layouts
- efficient KV cache management

---

## 12) What we are deliberately not doing

Not v1:
- pure dense attention + rope scaling only
- pure linear attention only
- pure local attention with no long-range route
- direct attempt at 12M tokens
- premature distributed-systems complexity before architecture validation

---

## 13) Success Criteria

### Architecture success
- stable training
- sparse model beats naive local-only baseline
- strong exact retrieval at long range
- lower memory growth than dense baseline

### Product success
- can load extremely large repos/docs in one pass
- practical 256K native context
- believable path to 1M

---

## 14) Immediate Next Build Steps

1. Implement `SparseCausalSelfAttention`
2. Implement block partitioning + summary tokens
3. Add global memory tokens to the decoder stack
4. Add every-6th-layer sparse mixer pattern
5. Train a 100M–300M validation model first
6. Run long-context evals before scaling to 1B

---

## 15) Final recommendation

**Build path:**
- prototype at **100M–300M**
- validate architecture
- scale to **1B**
- target **256K native**
- push toward **1M** only after kernel/inference proof

That is the highest-probability route to a real SSA SLM instead of a paper design that collapses under systems load.
