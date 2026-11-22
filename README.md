# Mini-PaLM: a small decoder-only Transformer from scratch

An educational, character-level language model written in **PyTorch**, inspired by the building blocks of Google's PaLM (RMSNorm, SwiGLU, causal self-attention). It comes with a training script and a **Streamlit app** to explore generation, next-character probabilities, training curves and inference speed.

> Academic project (ENSAH, Deep Learning course). Slides: [`présentationDeepLearning.pptx`](présentationDeepLearning.pptx). Code: [`implementation/`](implementation).

## Architecture

```mermaid
flowchart TD
    A[Characters] --> B[Embedding, dim 128]
    B --> C
    subgraph C[Transformer block x4]
        direction TB
        N1[RMSNorm] --> AT[Causal multi-head attention, 4 heads]
        AT --> R1((+))
        R1 --> N2[RMSNorm]
        N2 --> FF[SwiGLU feed-forward]
        FF --> R2((+))
    end
    C --> NF[Final RMSNorm]
    NF --> H[Linear head, vocab 69]
    H --> P[Next-character probabilities]
```

| Setting | Value |
|---|---|
| Parameters | 1,067,392 |
| Layers / heads / dim | 4 / 4 / 128 |
| Vocabulary | 69 characters (French letters, accents, digits, punctuation) |
| Sequence length / batch size | 64 / 32 |
| Optimizer | AdamW, learning rate 3e-4 |
| Training | 8 epochs on CPU, about 18 minutes |

**Differences from the real PaLM.** This is a simplified teaching model: blocks are sequential (pre-norm) rather than PaLM's parallel attention/feed-forward layout, there is no rotary or other positional encoding, and it is character-level. PaLM has 540 billion parameters; this model has about 1 million.

## Training results

The training history is saved in [`implementation/historique.json`](implementation/historique.json).

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Mean loss | 1.486 | 0.245 | 0.144 | 0.120 | 0.108 | 0.106 | 0.105 | 0.100 |

**Caveat.** The corpus is a small hand-written French text (about 5 KB) and there is no validation split, so the very low final loss mostly reflects memorization of the corpus, not generalization. The project demonstrates the architecture and training loop, not language-modelling quality.

## Streamlit app

Six tabs: text generation (length and temperature controls), next-character probabilities, training curves, performance benchmark (latency, tokens/second), architecture, and about.

## Run it

```bash
cd implementation
pip install -r requirements.txt
python train.py                # creates mini_palm.pt, historique.json, vocab.json
streamlit run app.py
```

A console mode is also available with `python utiliser_modele.py`.

## Repository structure

```
.
├── présentationDeepLearning.pptx   # Course presentation slides
└── implementation/
    ├── mini_palm.py                # Model: RMSNorm, SwiGLU, attention, blocks
    ├── corpus.py                   # Training text
    ├── train.py                    # Training loop + history saving
    ├── utiliser_modele.py          # Console generation
    ├── app.py                      # Streamlit app
    ├── mini_palm.pt                # Trained weights
    ├── historique.json             # Loss and timing history
    └── vocab.json                  # Character vocabulary
```

## References

- Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022
- Shazeer, *GLU Variants Improve Transformer*, 2020
- Zhang and Sennrich, *Root Mean Square Layer Normalization*, 2019
- Vaswani et al., *Attention Is All You Need*, 2017

## Author

**Hasnae Elballaoui**, AI and Digital Transformation engineering student (ENSAH)
[LinkedIn](https://www.linkedin.com/in/hasnae-elballaoui-312209256) · [GitHub](https://github.com/Hasnae112)
