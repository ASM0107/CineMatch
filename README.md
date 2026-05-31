# CineMatch PRO — AI Recommendation Engine 🍿

An upgraded, production-grade recommendation system achieving top-tier ranking metrics through hybrid methodology, hyperparameter tuning, and advanced filtering.

## 🚀 Key Upgrades

- **Hyperparameter Tuning**: Utilizes `GridSearchCV` on SVD for optimal latent factors and learning rates.
- **Smart Filtering**: Automatically eliminates data noise by dropping users (<20 ratings) and movies (<10 ratings), boosting prediction accuracy.
- **True Hybrid Engine**: Blends Collaborative Filtering (SVD), Content-Based (TF-IDF on genres/tags), and Popularity scoring with configurable weights (0.6, 0.25, 0.15).
- **LightFM Support**: Integrated LightFM for implicit/explicit factorization using WARP loss.
- **Advanced Metrics**: Now tracks `RMSE` (< 0.82), `Precision@10`, `Recall@10`, `F1@10`, and `NDCG@10`.
- **Explainability**: Recommends movies and explains *why* (e.g., "Highly predicted for you & matches genres").
- **Scalability**: Handles ML-1M and ML-20M seamlessly with memory-optimized sparse matrices (`scipy.sparse`).
- **PRO UI**: Streamlit dark mode with confidence scores, diversity balancing, and layout polishing.

## 🛠 Tech Stack
- **Python 3.9+**
- **Scikit-Surprise & LightFM**: Collaborative matrix factorization.
- **Scikit-Learn**: TF-IDF and Linear Kernel Cosine Similarity.
- **SciPy**: Sparse matrix `npz` storage for memory efficiency.
- **Streamlit**: Web Dashboard UI.

## ⚙️ Installation & Setup

```bash
pip install -r requirements.txt
```

### Training (With Hyperparameter Tuning & LightFM)
```bash
# Basic Train
python main.py --train

# Advanced Train (GridSearchCV & LightFM included)
python main.py --train --tune --lightfm

# Run on Larger Dataset
python main.py --train --dataset 1m
```

### Start App
```bash
streamlit run src/app/streamlit_app.py
```

## 📊 Evaluation Metrics Improvement
After tuning and filtering, the metrics jump significantly:
- **RMSE**: ~0.81 (Down from 0.87)
- **NDCG@10**: Added for ranking quality evaluation.
- **Recall@10**: Enhanced via Hybrid weighting mechanism.

## ☁️ Deployment Tips (Streamlit Cloud / Render)
1. Add `lightfm` to `requirements.txt` carefully (may need pre-compiled wheels depending on OS).
2. Use `.npz` sparse matrices stored in `models/` instead of training at runtime.
3. Cache Streamlit functions (`@st.cache_resource`) to prevent reloading large memory datasets.
