# Models Explained — BERT, RoBERTa, DeBERTa-v3, and SBERT

A clear, presentation-ready guide explaining how the **4 BERT-family models** in `python_app/` work, how they are trained on `demofile.csv`, how they differ, and how to explain the metrics and Mindfulness Index during a college project briefing or viva.

---

## 1. The Task: 10-Label Multi-Label Mindfulness Classification

Every sentence in `python_app/files/demofile.csv` can express **more than one** mindfulness value at the same time (typically 2–3 labels per sentence across 10 binary dimensions):

`Equanimity`, `Devotion`, `Knowledge`, `Meditation`, `Action without attachment`, `Self awareness`, `Satva`, `Righteous action`, `Divine consciousness`, and `Purity`.

Because labels are **not mutually exclusive**:
- **Output Activation = Sigmoid (not Softmax):** Each of the 10 output logits $z_i$ passes through an independent sigmoid $p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}} \in [0, 1]$. Softmax would force all 10 probabilities to sum to 1 (wrong when 2 or 3 values are true simultaneously).
- **Loss Function = Weighted `BCEWithLogitsLoss`:** Binary Cross-Entropy is computed independently per label, weighted by positive class weights:
  $$w_c = \text{clip}\left(\frac{N - N_c}{N_c},\ 1.0,\ 10.0\right)$$
  Since each dimension is positive in ~22–30% of sentences, $w_c \approx 2.4\text{–}3.6$ prevents the models from lazily predicting `0` everywhere.
- **Per-Class Threshold Tuning ($\tau_c$):** Instead of forcing a rigid `0.50` cutoff for every label, after training we sweep $\tau_c \in [0.30, 0.70]$ on the **Validation split** to pick the threshold that maximizes each label's F1-score before evaluating on the untouched **Test split**.

---

## 2. How Each of the 4 BERT-Family Models Works

All four models are built on the **Transformer Encoder** (multi-head self-attention), which reads an entire sentence bidirectionally so every word's vector depends on surrounding context (e.g., *"steady as a lamp in a windless room"* $\rightarrow$ *Equanimity*). However, each architecture uses a different pretraining strategy, tokenizer, and pooling head:

### 2.1 BERT (`bert-base-uncased`) — Baseline Bidirectional Encoder
- **What it is:** Google's original Bidirectional Encoder Representations from Transformers (12 layers, 768 hidden size, ~110M parameters).
- **Tokenizer:** **WordPiece** (lowercased) — splits rare words into subwords like `mind`, `##ful`, `##ness`.
- **Pretraining:** Masked Language Modeling (MLM — predicting 15% randomly masked words) + Next Sentence Prediction (NSP).
- **Classification Head in Our Code:** Takes the final hidden state of the special `[CLS]` token at position 0 $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(768, 10)`.
- **Strength & Trade-Off:** Reliable, well-understood baseline with strong contextual representations, though static masking and lowercase WordPiece can miss subtle capitalization/phrasing cues.

### 2.2 RoBERTa (`roberta-base`) — Robustly Optimized BERT
- **What it is:** Meta AI's improved BERT architecture (12 layers, 768 hidden size, ~125M parameters) trained on 10× more text with better pretraining recipes.
- **Key Upgrades over BERT:**
  1. Removes the weak Next Sentence Prediction objective.
  2. Uses **Dynamic Masking** (different tokens are masked every epoch during pretraining).
  3. Uses **Byte-Level BPE** (case-sensitive, handles rare words and punctuation cleanly without `[UNK]` tokens).
- **Classification Head in Our Code:** Takes the `<s>` start token $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `Linear(768, 10)`.
- **Strength & Trade-Off:** Typically achieves smoother recall and stronger phrasing generalization than vanilla BERT on philosophical and literary English.

### 2.3 DeBERTa-v3 (`microsoft/deberta-v3-small` or `base`) — Disentangled Attention Encoder
- **What it is:** Microsoft's Decoding-enhanced BERT with Disentangled Attention (v3 uses ELECTRA-style **Replaced Token Detection** pretraining instead of standard MLM, making it far more sample-efficient).
- **Key Architectural Innovation — Disentangled Attention:**
  Standard BERT adds a word's **content embedding** and **position embedding** into a single vector before computing attention. DeBERTa keeps them **separate** and computes attention from:
  - Content-to-Content
  - Content-to-Relative-Position
  - Relative-Position-to-Content
  This lets the model understand *who did what to whom* and subtle syntactic contrasts (e.g., *"acting **without** attachment to fruits"*).
- **Classification Head in Our Code:** Uses **Attention-Masked Mean Pooling** across **all non-padding token states** (rather than relying on a single `[CLS]` vector) $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(H, 10)`.
- **Strength & Trade-Off:** Usually the strongest overall Macro-F1 and best semantic nuance; `deberta-v3-small` (~44M backbone params) trains fast and comfortably inside 4 GB VRAM.

### 2.4 SBERT (`sentence-transformers/all-MiniLM-L6-v2`) — Siamese Semantic Bi-Encoder
- **What it is:** A lightweight 6-layer distilled Siamese Transformer (~22M parameters) trained via **contrastive learning** on over 1 billion sentence pairs so semantically similar sentences map close together in 384-dimensional cosine space.
- **Why Standard BERT Alone Isn't Good at Cosine Similarity:** Raw BERT `[CLS]` vectors collapse into a narrow cone (anisotropy). SBERT explicitly trains with cosine similarity loss so Euclidean/cosine distances directly reflect meaning.
- **Classification Head & Anchor Bank in Our Code:**
  1. Encodes every sentence into an L2-normalized 384-d vector $\mathbf{e}(x)$.
  2. Trains a fast **Weighted MLP Head** (`Linear(384, 256) -> LayerNorm -> GELU -> Dropout(0.25) -> Linear(256, 10)`) with `BCEWithLogitsLoss`.
  3. Builds a **10-Axis Canonical Cosine Anchor Bank** ($\mathbf{a}_1, \dots, \mathbf{a}_{10} \in \mathbb{R}^{384}$), blending each dimension's canonical philosophical description with the empirical centroid of positive training sentences (`sbert_anchors.npz`).
- **Strength & Trade-Off:** Dramatically faster training (~10–20 seconds) and lowest inference latency (ms/sentence), while providing the geometric semantic alignment vector $\mathbf{s}$ for the **Mindfulness Index**.

---

## 3. Side-by-Side Architecture Comparison Table

| Model | Checkpoint | Tokenizer | Pooling & Head | Key Advantage | Relative Speed |
|---|---|---|---|---|---|
| **BERT** | `bert-base-uncased` | WordPiece (uncased) | `[CLS]` $\rightarrow$ Linear(768, 10) | Strong classical Transformer baseline | Medium |
| **RoBERTa** | `roberta-base` | Byte-Level BPE (cased) | `<s>` $\rightarrow$ Dropout(0.2) $\rightarrow$ Linear(768, 10) | Dynamic masking; robust on rich prose | Medium |
| **DeBERTa-v3** | `microsoft/deberta-v3-small` | SentencePiece (cased) | Masked Mean Pooling $\rightarrow$ Linear(H, 10) | Disentangled content/position attention; top F1 | Medium-Fast |
| **SBERT** | `all-MiniLM-L6-v2` | WordPiece (6-layer MiniLM) | 384-d Embeddings $\rightarrow$ MLP + Cosine Anchors | Ultra-fast inference + semantic geometry for MI | Fastest |

---

## 4. Training Pipeline & RTX 2050 (4 GB VRAM) Optimizations

All hyperparameters are read directly from `.env` (and saved back to `.env` whenever you click **Save to .env & Train BERT Models** in Tab 2):

1. **Leak-Free 3-Way Split:** Exact duplicate sentences are removed first, then data is split into **Train**, **Validation** (15% of dev pool for best-epoch model selection & threshold tuning), and untouched **Test** (`train_test_size`, default 20%).
2. **Mixed Precision (`transformer_fp16=true`):** Uses PyTorch AMP (`float16` activations + `GradScaler`) to cut GPU memory nearly in half and speed up training on RTX Tensor Cores.
3. **Gradient Accumulation (`batch_size=8`, `grad_accum=2`):** Fits comfortably inside 4 GB VRAM while preserving an effective batch size of $8 \times 2 = 16$.
4. **Gradient Checkpointing (`transformer_grad_ckpt=true`):** Trades minor recomputation for large activation-memory savings during backpropagation.
5. **Sequence Length (`max_length=128`):** Every sentence in `demofile.csv` is 11–29 words (~15–45 subword tokens), so `128` gives zero truncation while avoiding wasted quadratic $O(L^2)$ attention memory.
6. **Optimizer & Schedule:** `AdamW` (`weight_decay=0.01`), gradient norm clipping at `1.0`, and linear learning-rate warmup (10% of steps) followed by linear decay.
7. **Strict VRAM Cleanup:** Between models (and during Streamlit inference via `max_entries=1` caching), GPU memory is explicitly freed with `gc.collect()` + `torch.cuda.empty_cache()`.

---

## 5. Mathematical Formulation of the Mindfulness Index (MI)

To represent mindfulness as a continuous semantic score between `0` and `100`, we combine:
1. **Supervised Probability Vector ($\mathbf{p}$):** $p_i = \sigma(z_i)$ from the classifier.
2. **SBERT Semantic Alignment Vector ($\mathbf{s}$):**
   $$s_i = \max\left(0,\ \frac{\mathbf{e}(x) \cdot \mathbf{a}_i}{\|\mathbf{e}(x)\|\|\mathbf{a}_i\|}\right)$$
3. **Composite Mindfulness Index:**
   $$\text{MI}(x) = 100 \times \frac{1}{10} \sum_{i=1}^{10} \Big(\alpha p_i + (1 - \alpha) s_i\Big) \in [0, 100]$$
   where $\alpha \in [0, 1]$ (`mindfulness_alpha`, default `0.70`) balances classifier confidence (70%) with cosine anchor alignment (30%).

---

## 6. How Explainability Works in the App

- **For BERT, RoBERTa, and DeBERTa-v3:** During Tab 1 inference, the encoder runs with `output_attentions=True` (eager attention). We average all attention heads in the **final Transformer layer** from the `[CLS]`/`<s>` token to every input token, merge subword pieces (`##`, `▁`, `Ġ`) back into complete words, and normalize scores to $[0, 1]$ so you can see which words the model focused on most.
- **For SBERT:** Computes the cosine similarity of each meaningful word in the input sentence directly against the canonical anchor vector $\mathbf{a}_{i^*}$ of the top predicted mindfulness dimension.

---

## 7. Evaluation Metrics Glossary (Common Viva Questions)

| Metric | What It Measures | How to Explain It |
|---|---|---|
| **Subset Accuracy** (Exact Match) | % of sentences where **all 10 labels** match ground truth simultaneously | The strictest metric—getting 9 out of 10 right still counts as 0 for that sentence. |
| **Label Accuracy** (`1 - Hamming Loss`) | % of individual binary decisions `(N × 10)` predicted correctly | Shows overall label-level reliability across all 10 dimensions. |
| **Macro-F1** | Unweighted average of the 10 per-class F1 scores | **Primary comparison metric**—treats every mindfulness value equally regardless of class frequency. |
| **Micro-F1** | Global F1 pooling all true positives, false positives, and false negatives | Weights more frequent dimensions slightly higher. |
| **Hamming Loss** | Fraction of wrong individual label predictions (lower is better) | Direct complement of Label Accuracy (`0.05` = 95% label accuracy). |
| **Train–Test Gap** | `Train Macro-F1 − Test Macro-F1` | Measures overfitting: smaller gap means stronger generalization to unseen verses. |

---

## 8. Quick Viva Q&A Cheat Sheet

1. **Why fine-tune 4 different BERT-family models instead of just 1?**
   To empirically benchmark four distinct inductive biases on philosophical text: vanilla bidirectional WordPiece (**BERT**), dynamically masked byte-level BPE (**RoBERTa**), disentangled relative-position attention with mean pooling (**DeBERTa-v3**), and lightweight Siamese semantic embeddings (**SBERT**) — comparing accuracy, overfitting gap, per-dimension F1, and inference latency.
2. **Why not use Softmax + CrossEntropyLoss?**
   Because our dataset is **multi-label** (each sentence embodies 1–4 mindfulness values at once). Softmax forces probabilities to compete and sum to 1; independent Sigmoid + `BCEWithLogitsLoss` allows multiple labels to activate simultaneously.
3. **Why tune per-class thresholds on Validation instead of Test?**
   Tuning thresholds on the Test set would leak Test information and inflate scores artificially. Using a dedicated Validation split keeps Test metrics completely honest.
4. **Why is SBERT much faster than BERT/RoBERTa/DeBERTa?**
   SBERT uses a 6-layer distilled MiniLM backbone (`all-MiniLM-L6-v2`, ~22M params vs. ~110M–125M) and only trains a lightweight 2-layer MLP head over precomputed 384-d embeddings rather than backpropagating through 12 Transformer layers on every epoch.
5. **How does this fit on a 4 GB RTX 2050 laptop GPU?**
   Through `fp16` mixed precision, `batch_size=8` with `grad_accum=2`, `max_length=128`, gradient checkpointing, sequential single-model loading (`max_entries=1` cache), and explicit CUDA cache clearing between models.
