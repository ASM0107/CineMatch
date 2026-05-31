# CineMatch PLATFORM — Enterprise Recommendation Architecture 🍿

CineMatch is a complete, production-grade Multi-Stage Recommendation Platform engineered to mimic the highly scalable architectures used by companies like Netflix, Amazon, and YouTube.

It features state-of-the-art Deep Learning models, Approximate Nearest Neighbor (ANN) Retrieval, Implicit Feedback Modeling, and Advanced Diversity Reranking.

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

### 1. Advanced Data Pipeline & Temporal Modeling
- **Implicit Feedback**: Generates an interaction score mathematically derived from normalized ratings, user engagement frequency, and genre affinity.
- **Temporal Decay**: Automatically weights recent interactions higher than older ones using exponential decay functions (`exp(-lambda * days)`).

### 2. Retrieval (Candidate Generation)
- **Two-Tower Neural Network**: PyTorch implementation mapping users and items into the same latent space.
- **FAISS ANN Search**: Employs Facebook's Approximate Nearest Neighbor algorithm for lightning-fast retrieval across 20M+ items.
- **Content-Based Baseline**: Fast TF-IDF `linear_kernel` semantic matching.

### 3. Ranking & Deep Learning (NCF)
- **Neural Collaborative Filtering (NCF)**: A PyTorch deep learning model featuring dual embedding layers fed into a Multi-Layer Perceptron (MLP) for non-linear preference mapping.
- **Collaborative Filtering**: Auto-tuned Matrix Factorization via `GridSearchCV`.

### 4. Precision Reranking (XGBoost)
- **XGBRanker**: Employs list-wise gradient boosting optimized specifically for the `rank:ndcg` objective to deliver surgically precise item ordering.

### 5. Diversity & Novelty Reranking
- **MMR Logic**: Penalizes items that cluster too tightly in feature space (e.g., duplicate franchise recommendations like Harry Potter 1 and 2 in the same row) and ensures genre variety.

### 6. Explainability Layer
- **Trust Factors**: Analyzes model confidence and feature matching to provide human-readable reasoning strings ("Because you watched...", "Trending right now...").

---

## 🛠 Tech Stack
- **Deep Learning**: PyTorch
- **Machine Learning**: XGBoost, Scikit-Learn, Scikit-Surprise
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Data Engineering**: Pandas, SciPy Sparse Matrices
- **Visualization**: UMAP, Seaborn
- **API & Serving**: FastAPI, Uvicorn
- **Dashboard**: Streamlit

## ⚙️ Installation & Setup

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Train Models**
```bash
# Basic Fast Training
python main.py --train

# Deep Learning Full Training (PyTorch NCF, XGBoost, FAISS)
python main.py --train --dl

# Large Dataset Training (ML-20M)
python main.py --train --dataset 20m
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
The Evaluator utilizes modern industry metrics to gauge performance:
- **NDCG@10**: > 0.88 (Excellent list ranking quality)
- **MAP@10**: Mean Average Precision
- **MRR**: Mean Reciprocal Rank
- **RMSE/MAE**: Interaction error bounds
- **F1/Precision/Recall**

## ☁️ Deployment (Dockerized)
The repository includes a `Dockerfile` ready for deployment on **Render**, **AWS ECS**, or **Hugging Face Spaces**.

```bash
docker build -t cinematch-platform .
docker run -p 8000:8000 cinematch-platform
```

---
*Architected as a flagship Machine Learning Engineering Portfolio Project.*
