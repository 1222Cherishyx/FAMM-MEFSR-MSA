# FAMM-MEFSR-MSA
Multimodal Sentiment Analysis Method Combining Fusion Attention and Self-Supervised Reconstruction

## Method Overview

```text
Text / Visual / Audio features
          │
          ▼
    Modality projection
          │
          ▼
  FAMM fusion attention
          │
          ▼
  DGWF dynamic gated weighted fusion
          │
          ▼
  MEFSR multimodal embedding fusion and semantic reconstruction
          │
          ▼
    Output module
```

- **FAMM**: multi-layer multi-head self-attention and cross-modal attention to capture sequence-level inter-modal interactions.
- **DGWF**: dynamically adjusts the weights of text, visual, and audio modalities according to their semantic similarity in the CLIP space.
- **MEFSR**: aligns cross-modal semantics via self-supervised reconstruction, enhancing the completeness and consistency of the fused representation.
- **Loss**: `L_total = L_cls + γ(λ1·L_align + λ2·L_detail)`, with default `γ = 0.1` and `λ1 = λ2 = 0.5`.
