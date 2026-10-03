# Product Entity Resolution

An advanced, end-to-end pipeline for **Product Entity Resolution** (Record Linkage / Deduplication). This repository provides a comprehensive framework to match product listings across different e-commerce sources (such as Abt and Buy.com) by leveraging both traditional lexical search and state-of-the-art dense retrieval and reranking models.

---

## 🚀 Features & Architecture

This project implements a multi-stage Entity Resolution pipeline consisting of **Blocking (Candidate Generation)** and **Matching (Reranking/Scoring)**, allowing for high recall and high precision at scale.

### 1. Blocking Strategies

To reduce the the comparison space, the pipeline implements several end-to-end ER techniques:

* **Lexical Blocking (BM25):** Fast, sparse-retrieval blocking based on exact token overlap.
* **Semantic Blocking (Bi-Encoder):** Semantic blocking using blazing-fast sentence transformers (e.g., `BAAI/bge-small-en-v1.5`) to capture contextual similarity.
* **Hybrid Blocking:** Fuses the candidate pairs of Lexical Blocking and Semantic Blocking to maximize candidate recall.

### 2. Matching & Reranking

Once candidate pairs are generated, deep learning models score the pairs to make the final match/non-match decision:

* **Cross-Encoders:** High-accuracy pair scoring using models like `ms-marco-electra-base` or `ms-marco-MiniLM`.
* **ColBERT:** Late-interaction architectures that balance the speed of bi-encoders with the deep contextual understanding of cross-encoders.

---

## 📁 Project Structure

While the full repository includes various modules, the core evaluation flow relies on a central library (`lib.py`) that orchestrates the data loading, model inference, and metric calculation.

```text
Product-Entity-Resolution/
│
├── data/                       # Contains datasets (e.g., Abt-Buy)
│   ├── normalized_Abt_gpt.csv  # GPT-normalized Abt product listings
│   ├── normalized_Buy_gpt.csv  # GPT-normalized Buy product listings
│   └── truth_abt_buy.csv       # Ground truth matches
│
├── lib.py                      # Core functions for blocking, ColBERT, and Cross-Encoders
├── eval_abt_buy.py             # Evaluation script for the Abt-Buy dataset
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies

```

---

## ⚙️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/dimkar121/Product-Entity-Resolution.git
cd Product-Entity-Resolution

```


2. **Set up a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

```


3. **Install dependencies:**
*(Ensure you have PyTorch installed with the appropriate CUDA version for your hardware to accelerate transformer models).*
```bash
pip install -r requirements.txt

```



---

## 🚀 Usage

The repository includes evaluation scripts that run the full pipeline on benchmark datasets. Below is an overview of how the pipeline operates, based on the evaluation script that uses the ABT-BUY benchmark dataset.

### Running an Evaluation

The evaluation script sequentially tests different blocking and matching combinations, outputting intermediate CSVs and a final metrics report.

```python
import lib
import pandas as pd

# 1. Load Data
df_a = pd.read_csv("./data/normalized_Abt_gpt.csv", encoding='latin1')
df_b = pd.read_csv("./data/normalized_Buy_gpt.csv", encoding='latin1')
truth_df = pd.read_csv("./data/truth_abt_buy.csv")

# 2. Run Hybrid Blocking (BM25 + FAISS)
eval_df, blocking_time, recall, precision, f1 = lib.evaluate_hybrid_pipeline(
    df_a=df_a, df_b=df_b, truth_df=truth_df,
    id_col_a="idAbt", id_col_b="idBuy",
    text_columns_a=["name", "description"],
    text_columns_b=["name", "description"],
    model_name="BAAI/bge-small-en-v1.5",
    fetch_k=40, final_k=5, dataset_name="Abt-Buy"
)

# 3. Rerank with a Cross-Encoder
eval_df, matching_time, recall, precision, f1 = lib.run_cross_encoder_evaluation(
    eval_df,
    model_name="cross-encoder/ms-marco-electra-base",
    total_true_matches=len(truth_df),
    batch_size=36,
    decision_threshold=0.5
)

```

---

### 🗄️ Datasets and Execution Scripts

Each benchmark dataset has a dedicated execution script configured with the appropriate data paths, ID columns, and evaluation metrics. 

| Executable Script | Target Dataset |
| :--- | :--- |
| `abt_buy.py` | **ABT-BUY** |
| `amazon_google.py` | **AMAZON-GOOGLE** |
| `amazon_walmart.py` | **AMAZON-WALMART** |
| `retailers_clean.py` | **RETAILERS-C** |
| `retailers_dirty.py` | **RETAILERS-D** |
| `wdc_products.py` | **WDC-PRODUCTS** |

---

## 📊 Evaluation & Metrics

The pipeline automatically tracks and exports execution metrics to `ABT-BUY_metrics.csv`. For every combination of blocking and matching, it records:

* **Precision:** Percentage of predicted matches that are correct.
* **Recall:** Percentage of actual true matches successfully found.
* **F1-Score:** Harmonic mean of Precision and Recall.
* **Time:** Execution time for the blocking or matching phase, crucial for assessing scalability.

Evaluated Pipelines include:

* BM25 Blocking $\rightarrow$ Cross-Encoder / ColBERT
* Bi-Encoder Blocking $\rightarrow$ Cross-Encoder / ColBERT
* Hybrid (BM25 + Bi-Encoder) Blocking $\rightarrow$ Cross-Encoder / ColBERT
* LLM-Canonicalized BM25 Blocking $\rightarrow$ Cross-Encoder / ColBERT

---

## 🤝 Contributing

Contributions are welcome! If you want to add new embedding models, datasets, or optimize the FAISS indexing, feel free to open a Pull Request.

## 📝 License

Distributed under the MIT License.
