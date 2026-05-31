# CineMatch PLATFORM — Large-Scale Recommendation Architecture 🍿

CineMatch has evolved into a state-of-the-art recommendation platform designed similarly to production architectures used by Netflix, YouTube, and Amazon. It implements a multi-stage funnel and models user behavior through implicit feedback.

## 🚀 Architectural Overview

### Multi-Stage Pipeline Funnel
Instead of relying on a single algorithm, the system passes users through a heavily optimized funnel:
1. **Candidate Generation (Retrieval)**: Fast semantic searches (TF-IDF + KNN) and popularity fallbacks narrow down millions of items to the top ~200 highly relevant candidates.
2. **Precision Ranking**: The advanced Collaborative Filtering model (SVD optimized via `GridSearchCV`) scores and orders the retrieved candidates based on predicted interaction affinity.
3. **Diversity Reranking**: Applies critical business logic—filtering out already watched items, penalizing sequel duplication, and enforcing diversity.
4. **Explainability Layer**: Appends dynamically generated reasoning strings (e.g., "Trending globally right now", "Similar vibe to X") to build user trust.

### Implicit Feedback Modeling
Explicit 1-5 star ratings are converted into advanced **Implicit Interaction Scores**. 
The system calculates real-world engagement by evaluating:
- **Normalized Rating** (40%)
- **Recency Score** via timestamps (30%)
- **Watch Frequency Proxy** (20%)
- **Genre Affinity** (10%)

## 🛠 Tech Stack
- **Python 3.9+**
- **Scikit-Surprise**: Implicit SVD matrix factorization.
- **Scikit-Learn**: TF-IDF and Linear Kernel Cosine Similarity.
- **SciPy**: Sparse matrix storage.
- **Streamlit**: Web Dashboard UI.

## ⚙️ Installation & Setup

```bash
pip install -r requirements.txt
```

### Training The Platform
```bash
# Basic Train
python main.py --train

# Advanced Tuning Train
python main.py --train --tune

# Run on ML-1M or ML-20M (Scalable)
python main.py --train --dataset 1m
```

### Launch Streamlit Dashboard
```bash
streamlit run src/app/streamlit_app.py
```

## 📊 Scalability & Efficiency
- **Memory Optimized**: Employs `scipy.sparse.npz` matrices for the candidate generation retrieval step.
- **Batch Processing**: The DataCleaner efficiently handles and drops long-tail noisy data points.
- **Modular Design**: The `src/recommenders` directory breaks down each funnel stage into independently maintainable classes (`retrieval.py`, `ranking.py`, `reranking.py`, `explainability.py`).

---
*Developed for advanced Machine Learning Engineering and Recommender Systems portfolios.*
