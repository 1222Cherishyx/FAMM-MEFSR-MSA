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

## Environment

```bash
pip install -r requirements.txt
```

The environment of working experiment: **Python 3.10 + CUDA 12.1 + PyTorch 2.1.0+cu121**. The training script reads pre-extracted features directly and does not download models online; `src/feature_extractors.py` is an optional feature extraction utility.

## Data

This repository does not provide datasets. Please obtain CMU-MOSI, CMU-MOSEI, or CH-SIMS yourself and place them in the `aligned_50.pkl` format:

```text
data/
├── MOSI/aligned_50.pkl
├── MOSEI/aligned_50.pkl
└── CH-SIMS/aligned_50.pkl
```

