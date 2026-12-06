# Models Explained — BERT, RoBERTa, DeBERTa-v3 & SBERT (`python_app/`)

A clear, presentation-ready guide explaining **how our 4 BERT-family Transformer models work**, **how they are trained and evaluated on the 10-label Bhagavad Gita dataset (`train.csv`)**, how the **Polarity-Aware Mindfulness Index** works, and concise answers for viva / project briefings.

---

## 1. The Task & Dataset Context

Every Bhagavad Gita verse in `python_app/files/train.csv` (2,087 unique cleaned verses) is classified simultaneously into **10 independent binary labels** (**Multi-Label Classification**, not single-class classification):

- **9 Positive Mindfulness Dimensions:**
  `Wisdom`, `Knowledge`, `Righteous action without attachment`, `Equanimity`, `Self awareness`, `Meditation`, `Devotion`, `Liberation`, `Divine consciousness`
- **1 Negative / Shadow Label:**
  `Negative` (selfish desire, greed, anger, delusion, fear, dishonor, arrogance)

### Why Multi-Label Matters Here
1. **Multiple values co-occur:** A single verse like Gita 2.48 (*"Perform work... alike in success and defeat"*) belongs to **both** `Righteous action without attachment` **and** `Equanimity` (`Total = 2`).
2. **Mixed verses exist:** A warning verse like Gita 2.33 (*"if you do not participate in this battle against evil, you will incur sin..."*) carries both `Righteous action without attachment` **and** `Negative`.
3. **Neutral narrative verses exist:** 193 verses (~9.2%) have `Total = 0` (pure narrative dialogue with all 10 labels set to `0`).

Because labels are **not mutually exclusive**, all 4 models output **10 independent sigmoid probabilities** $p_c = \sigma(z_c) \in [0, 1]$ instead of a single Softmax distribution.

---

## 2. What Does Hugging Face Do in This Project?

**Hugging Face** (`transformers` and `sentence-transformers`) provides:
1. **Pretrained language models & tokenizers** downloaded once and cached locally (in a guaranteed-writable `python_app/hf_cache/` folder via `config.ensure_writable_hf_cache()`).
2. **Transfer Learning:** Instead of teaching a neural network English grammar and philosophical vocabulary from scratch on 2,087 verses, we start from models already pretrained on billions of words and **fine-tune** them for our 10 Bhagavad Gita dimensions.

---

## 3. Architecture Breakdown of the 4 BERT-Family Models

| Model | Default Checkpoint (`.env`) | Tokenizer | Key Architectural Innovation | Pooling & Classification Head | Best Strength |
|---|---|---|---|---|---|
| **1. BERT** | `bert-base-uncased` (~110M params) | WordPiece (`##` subwords) | Original bidirectional self-attention encoder (Masked LM + Next Sentence Prediction) | `[CLS]` token → `Dropout(0.1)` → `Linear(768, 10)` | Clean, well-understood Transformer baseline |
| **2. RoBERTa** | `roberta-base` (~125M params) | Byte-Level BPE (`Ġ` prefix) | Removes NSP, trains 10× longer on 160 GB text with **dynamic masking** each epoch | `<s>` token → `Dropout(0.2)` → `Linear(768, 10)` | Strong contextual handling of poetic/philosophical phrasing |
| **3. DeBERTa-v3** | `microsoft/deberta-v3-small` (~44M params) | SentencePiece (`▁` prefix) | **Disentangled Relative Attention** (separates *what* a word means from *where* it sits) + **ELECTRA Replaced Token Detection** pretraining | **Masked Mean Pooling** over all non-padding tokens → `Dropout(0.1)` → `Linear(768, 10)` | Highest accuracy-per-parameter; captures subtle clauses like *"action **without** attachment"* |
| **4. SBERT** | `sentence-transformers/all-MiniLM-L6-v2` (~22M params) | WordPiece | **Siamese bi-encoder** trained with contrastive cosine similarity so full-sentence meaning maps to a single 384-d unit vector | Frozen 384-d L2-normalized embedding → `Linear(384, 256) → LayerNorm → GELU → Dropout(0.25) → Linear(256, 10)` + **10 Canonical Anchor Vectors** | Ultra-fast on CPU (~15s training, ~2–5 ms/verse inference) + powers semantic cosine alignment |

### Detailed Explanation of Each Model

#### 1. BERT (`bert-base-uncased`)
- **How it reads a verse:** Prepends a special `[CLS]` token, splits words into WordPiece subwords, and passes them through 12 bidirectional Transformer layers where every word attends to every other word (both left and right context).
- **How it predicts:** Takes the final hidden vector of `[CLS]` (dimension 768) as a verse summary and maps it through a 10-output linear layer + sigmoid.
- **Role in our project:** Serves as the canonical deep-learning baseline to quantify gains from improved pretraining (RoBERTa) and disentangled attention (DeBERTa-v3).

#### 2. RoBERTa (`roberta-base`)
- **What changed from BERT:** Uses Byte-Level BPE (never produces `[UNK]` tokens on Sanskrit terms like *Sankhya*, *gunas*, *dharma*, *samadhi*, *Arjuna*), drops Next Sentence Prediction, and generates fresh masks dynamically every pretraining epoch.
- **How we configure it:** Uses the `<s>` token with slightly stronger regularization (`Dropout(0.2)`) to prevent overfitting on ~1,400 training verses.

#### 3. DeBERTa-v3 (`microsoft/deberta-v3-small`)
- **What makes it unique:**
  1. **Disentangled Attention:** Standard BERT adds word embedding + position embedding into one vector. DeBERTa-v3 keeps content vector $H_i$ and relative position vector $P_{i|j}$ separate and computes Content-to-Content, Content-to-Position, and Position-to-Content attention explicitly. That helps distinguish negation and nuance (*"work"* vs *"never to the fruit of work"*).
  2. **ELECTRA-style Replaced Token Detection:** During pretraining, the model learned to spot subtly replaced words across **every** token position (not just 15% masked tokens), making `deberta-v3-small` remarkably data-efficient.
  3. **Masked Mean Pooling:** Instead of relying solely on the `[CLS]` token, our code averages all non-padding token vectors:
     $$h_{\text{mean}} = \frac{\sum_{t=1}^{L} m_t \cdot h_t}{\sum_{t=1}^{L} m_t}$$
     so every clause in a long multi-sentence verse contributes directly to the 10 label logits.

#### 4. SBERT (`sentence-transformers/all-MiniLM-L6-v2`)
- **Why standard BERT embeddings aren't enough for similarity:** Out of the box, BERT's `[CLS]` vector is not geometry-aligned for cosine similarity. SBERT fine-tunes a lightweight 6-layer MiniLM encoder using Siamese contrastive pairs so semantically related sentences lie close together on a 384-dimensional unit hypersphere.
- **Two-part design in our app:**
  1. **MLP Classification Head:** Encodes verses into 384-d vectors once, then trains a compact 2-layer MLP (`384 → 256 → 10`) with LayerNorm, GELU, and Dropout(0.25) for 50 epochs — taking only seconds even on CPU.
  2. **Canonical Cosine Anchor Bank (`sbert_anchors.npz`):** For each of the 10 labels, we construct a unit-norm anchor vector by blending **50%** the SBERT embedding of a rich Bhagavad Gita canonical description (`CANONICAL_ANCHOR_TEXTS[dim]`) with **50%** the centroid of all training verses labeled `1` for that dimension. At inference time, cosine similarity $s_c = \text{clip}(e(x)^\top a_c, 0, 1)$ gives a transparent semantic alignment score for every dimension.

---

## 4. End-to-End Training Pipeline (`train_transformers.py`)

Every run triggered from **Tab 2** or `python python_app/train_transformers.py` follows the exact same leak-free pipeline:

1. **Text Cleaning & Deduplication (`config.load_training_dataframe`)**
   - Repairs UTF-8 mojibake (`â€œ`, `â€™`, `â€”`) in 207+ verses, normalizes Unicode (`NFKC`), validates all 10 binary columns (`0`/`1`), and removes exact lowercase duplicate verses (2,096 → 2,087) **before** splitting so no verse ever leaks between Train and Test.
2. **Stratified Train / Validation / Test Split**
   - Strictly holds out the Test split (`train_test_size`, default `20%`), then splits the remaining 80% into Train (`85%` of dev = `68%` total) and Validation (`15%` of dev = `12%` total).
   - Uses multi-label stratification (`MultilabelStratifiedShuffleSplit` if installed, else rarest-active-label stratification) so rare labels like **`Equanimity` (6.73%)** and **`Meditation` (7.78%)** plus **`Total=0` neutral verses (9.2%)** appear in the same proportion in Train, Val, and Test.
3. **Class-Imbalance Weighted Loss (`BCEWithLogitsLoss`)**
   - Positive label frequencies range from 6.73% (`Equanimity`) to 26.72% (`Divine consciousness`). Without weighting, a model can score high accuracy by predicting mostly `0`.
   - We compute per-class positive weights strictly from the **Train** split:
     $$w_c = \text{clip}\!\left(\frac{N_{\text{train}} - N_{c,\text{pos}}}{N_{c,\text{pos}}},\ 1.0,\ 12.0\right)$$
     and optimize `BCEWithLogitsLoss(pos_weight=w)`.
4. **Optimization & Hardware Safety (GPU 4 GB VRAM + CPU Support)**
   - Optimizer: **AdamW** (`weight_decay = 0.01`) with **10% linear warmup + linear decay** scheduler and gradient norm clipping (`max_norm = 1.0`).
   - Low-VRAM / RTX 2050 optimizations: `batch_size = 8`, `grad_accum = 2` (effective batch = 16), `fp16` mixed precision on CUDA (automatically disabled on CPU), gradient checkpointing, and `torch.cuda.empty_cache()` between models.
   - `transformer_device` in `.env` lets you choose `auto` (GPU if available, else CPU), `cpu`, or `cuda`.
5. **Best-Epoch Checkpointing & Per-Class Validation Threshold Tuning**
   - After every epoch, we evaluate on the **Validation** split and save `model_state.pt` whenever Validation Macro-F1 improves.
   - After restoring the best checkpoint, if `tune_thresholds = true`, we grid-search each class's decision threshold $\tau_c \in [0.25, 0.75]$ (step `0.02`) on **Validation** probabilities to maximize per-class F1, then evaluate once on the untouched **Test** split.

---

## 5. Polarity-Aware Mindfulness Index (0–100)

Because the new schema contains **9 positive mindfulness dimensions** and **1 `Negative` dimension**, simply averaging all 10 probabilities would wrongly increase a verse's Mindfulness Index when `Negative` is high.

Instead, `predict_utils.compute_mindfulness_index()` separates positive and negative signals:

1. **Dimension Score Fusion** (for each label $c \in \{1, \dots, 10\}$):
   $$f_c = \begin{cases} \alpha \cdot p_c + (1 - \alpha) \cdot s_c & \text{if SBERT anchor similarity } s_c \text{ is available (default } \alpha = 0.70\text{)} \\ p_c & \text{otherwise} \end{cases}$$
2. **Positive Mindfulness Mean** across the 9 positive dimensions $\mathcal{P}$:
   $$M_{\text{pos}} = \frac{1}{9} \sum_{c \in \mathcal{P}} f_c$$
3. **Negative Damping** using $f_{\text{Negative}}$:
   $$\text{MI}(x) = 100 \times \text{clip}\Big(M_{\text{pos}} \times \big(1 - 0.5 \cdot f_{\text{Negative}}\big),\ 0,\ 1\Big)$$

- **Purely negative verse** (low positive scores, `Negative ≈ 0.90`): MI stays very low while `Negative Score` clearly flags ~90% (red bar in Tab 1).
- **Mixed cautionary verse** (high `Righteous action without attachment` + `Negative`): Positive mindfulness is preserved but proportionally moderated by the negative warning.
- **Purely mindful verse** (high positive dimensions, `Negative ≈ 0.02`): Damping factor $\approx 0.99$, leaving the full positive score intact.

---

## 6. Explainability (Why Did the Model Predict This?)

- **BERT / RoBERTa / DeBERTa-v3:** Loads with `attn_implementation="eager"` at inference time, extracts the **final Transformer layer's self-attention weights** from `[CLS]`/`<s>` across all attention heads, merges WordPiece (`##`), BPE (`Ġ`), or SentencePiece (`▁`) subwords back into readable whole words, and normalizes scores to `[0, 1]`.
- **SBERT:** Encodes unique words from the verse and computes their cosine similarity against the top predicted label's **Canonical Anchor Vector**.

---

## 7. Evaluation Metrics Glossary (Shown in Tab 3)

| Metric | Formula / Meaning | Why We Track It |
|---|---|---|
| **Macro-F1** *(Primary metric)* | Unweighted average of F1 across all 10 labels | Treats rare `Equanimity` (6.7%) equally with common `Divine consciousness` (26.7%) |
| **Micro-F1** | Global precision & recall pooled across all $N \times 10$ binary decisions | Reflects overall decision accuracy weighted by label frequency |
| **Label Accuracy** | $1 - \text{Hamming Loss}$ (fraction of all $N \times 10$ binary slots predicted right) | Intuitive per-label correctness percentage |
| **Subset Accuracy** | Exact match across all 10 labels simultaneously (all 10 must match `0`/`1`) | Strictest possible multi-label metric |
| **Hamming Loss** | Fraction of wrong binary label predictions (lower is better) | Measures average per-label error rate |
| **Train–Test Gap** | $\text{Train Macro-F1} - \text{Test Macro-F1}$ | Immediately reveals overfitting in Tab 3 |
| **Latency (ms/sent)** | Average end-to-end inference time per verse on the Test split | Shows speed vs. accuracy trade-off (SBERT vs. full encoders) |

---

## 8. Quick Viva / Briefing Q&A

**Q1: Why did you compare 4 BERT-family models instead of using just one?**
> Each model represents a different architectural trade-off: **BERT** is the standard bidirectional baseline, **RoBERTa** improves tokenization (BPE) and pretraining scale, **DeBERTa-v3** introduces disentangled content/position attention with mean pooling for nuanced philosophical clauses, and **SBERT** trades slight fine-tuned capacity for 10× faster CPU inference and cosine-interpretable embeddings.

**Q2: Why use `BCEWithLogitsLoss` with `pos_weight` instead of `CrossEntropyLoss`?**
> `CrossEntropyLoss` assumes exactly **one** label is true per verse (mutually exclusive classes). Our Bhagavad Gita verses can have **0, 1, 2, or 3** simultaneous labels, so we need 10 independent binary sigmoids (`BCEWithLogitsLoss`). Adding `pos_weight` prevents the models from ignoring rare classes like `Equanimity` (6.73%) or `Meditation` (7.78%).

**Q3: Why tune thresholds on the Validation split instead of the Test split?**
> Tuning thresholds on the Test split causes **data leakage** and artificially inflates reported performance. By tuning $\tau_c$ strictly on the Validation split and keeping the Test split untouched until final reporting, all numbers in Tab 3 are scientifically unbiased.

**Q4: How do you prevent `Negative` verses from getting a high Mindfulness Index?**
> Our Polarity-Aware Mindfulness Index averages only the **9 positive dimensions** and multiplies the result by $(1 - 0.5 \cdot f_{\text{Negative}})$, while also displaying `Negative Score` explicitly in the UI and Power BI exports.

**Q5: How does this run smoothly on both a 4 GB RTX 2050 GPU and a CPU-only machine?**
> On CUDA GPUs, `train_transformers.py` automatically enables `fp16` mixed precision, gradient accumulation (`batch_size=8 × 2`), gradient checkpointing, and clears VRAM between models. On CPU-only servers (or when `transformer_device="cpu"` in `.env`), `fp16` cleanly turns off, SBERT trains in seconds, and PyTorch can be installed via the lightweight CPU wheel without NVIDIA packages.
