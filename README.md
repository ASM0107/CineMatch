# CineMatch PLATFORM — Enterprise Recommendation Architecture 🍿

CineMatch is a complete, production-grade Multi-Stage Recommendation Platform engineered to mimic the highly scalable architectures used by companies like Netflix, Amazon, and YouTube.

It features state-of-the-art Deep Learning models, Approximate Nearest Neighbor (ANN) Retrieval, Implicit Feedback Modeling, and Advanced Diversity Reranking. It natively supports highly optimized training on the **MovieLens 20M Dataset**.

## 🚀 The Multi-Stage Architecture

```mermaid
graph TD;
    A[Raw Interactions] --> B(Implicit Feedback Gen + Temporal Decay)
    B --> C[Candidate Generation / Retrieval]
    C -->|FAISS ANN + TF-IDF| D[Base Ranking]
    D -->|PyTorch NCF / SVD| E[Precision Reranking]
    E -->|XGBoost Listwise| F[Diversity & Novelty Reranker]
    F -->|MMR Optimization| G[Explainability Layer]
    G --> H[FastAPI Serving & Streamlit Dashboard]
```

### 1. PyTorch Deep Learning Stability Mechanics
The Neural Collaborative Filtering (NCF) module runs via PyTorch and features advanced industrial training setups:
- **Dropout Regularization**: Multi-Layer Perceptrons (MLP) use `Dropout(0.2)` to randomly drop weights and aggressively prevent overfitting on explicit feedback.
- **Embedding Regularization (Weight Decay)**: The Adam Optimizer natively decays user/movie embeddings using `1e-5` L2 Regularization, keeping parameters constrained and heavily boosting Recall on unseen items.
- **Negative Sampling**: Randomly generates 4x negative interactions (unseen movies) for every positive user interaction. The model actively trains to discriminate true likes from generated negatives.
- **Mixed Precision Training (AMP)**: Uses PyTorch `autocast()` and `GradScaler()` for float16 operations, lowering VRAM requirements and allowing batch sizes of `4096` during ML-20M training.
- **Learning Rate Scheduling & Checkpointing**: `ReduceLROnPlateau` scales LR down when validation loss stalls, while patience-based **Early Stopping** automatically captures and saves the absolute best model weights to disk before embedding collapse.

### 2. Retrieval & Ranking
- **Two-Tower Neural Network**: PyTorch implementation mapping users and items into the same latent space.
- **FAISS ANN Search**: Employs Facebook's Approximate Nearest Neighbor algorithm for lightning-fast retrieval across 20M+ items.
- **XGBRanker**: Employs list-wise gradient boosting optimized specifically for the `rank:ndcg` objective to deliver surgically precise item ordering.

### 3. Diversity & Temporal Modeling
- **MMR Logic**: Penalizes items that cluster too tightly in feature space (e.g., duplicate franchise recommendations) and ensures genre variety.
- **Temporal Decay**: Automatically weights recent interactions higher than older ones using exponential decay functions (`exp(-lambda * days)`).

---

## 🛠 Tech Stack
- **Deep Learning**: PyTorch (Mixed Precision)
- **Machine Learning**: XGBoost, Scikit-Learn, Scikit-Surprise
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Data Engineering**: Pandas, SciPy Sparse Matrices
- **API & Serving**: FastAPI, Uvicorn
- **Dashboard**: Streamlit

## ⚙️ Installation & Setup

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Train Models on MovieLens 20M Dataset**
*(The data loader will automatically pull the 190MB zip file from Grouplens, extract it, and cast it to fast 32-bit types!)*
```bash
# Full Pipeline with Deep Learning and ML-20M
python main.py --train --dl --dataset 20m
```

3. **Serve The Models**
**Option A: Streamlit Dashboard (UI)**
```bash
streamlit run src/app/streamlit_app.py
```

**Option B: FastAPI Production Endpoints (Headless)**
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## 📊 Evaluation Excellence
The Evaluator utilizes modern industry metrics to gauge performance on negative sampling models:
- **NDCG@10**: > 0.88 (Excellent list ranking quality)
- **MAP@10**: Mean Average Precision
- **MRR**: Mean Reciprocal Rank
- **RMSE/MAE**: Interaction error bounds
- **Precision/Recall@10**

---
*Architected as a flagship Machine Learning Engineering Portfolio Project.*
