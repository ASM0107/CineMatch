# CineMatch — AI Movie Recommendation System 🎬

CineMatch is a production-quality, intermediate-level Machine Learning project that recommends movies to users based on their watch history, ratings, genre preferences, and similar movies. 

It leverages real-world recommendation system architectures, combining **Content-Based Filtering** and **Collaborative Filtering** into a smart **Hybrid Recommendation Engine**.

---

## 🚀 Features

- **Content-Based Filtering**: Recommends movies similar to ones you like using TF-IDF vectorization on genres and tags, followed by Cosine Similarity scoring.
- **Collaborative Filtering**: Predicts how much you will like an unseen movie based on your past ratings and similar users' tastes using Matrix Factorization (SVD via Surprise library).
- **Hybrid System**: Intelligently blends both approaches to overcome cold-start limitations and provide highly personalized suggestions.
- **Top Trending**: Discovers universally popular and highly-rated movies.
- **Interactive UI**: A sleek, dark-themed dashboard built with Streamlit to easily interact with the ML models.
- **Automated Data Pipeline**: Automatically downloads and preprocesses the MovieLens Latest Small dataset.

---

## 🏗 Architecture

```mermaid
graph TD;
    A[MovieLens Dataset] --> B(Data Preprocessing)
    B --> C[Content-Based TF-IDF]
    B --> D[Collaborative SVD]
    C --> E{Hybrid Engine}
    D --> E
    E --> F[Streamlit Web App]
```

- **src/utils/**: Data downloading and loading logic.
- **src/preprocessing/**: Data cleaning, feature engineering (extracting years, parsing tags).
- **src/recommenders/**: ML logic implementation (SVD, Cosine Similarity, Hybrid logic, Model Evaluator).
- **src/app/**: Streamlit frontend.
- **models/**: Serialized Joblib models for fast inference.

---

## 🛠 Tech Stack
- **Python 3.9+**
- **Pandas & NumPy**: Data manipulation
- **Scikit-Learn**: TF-IDF & Cosine Similarity
- **Scikit-Surprise**: SVD Matrix Factorization
- **Streamlit**: Web Dashboard UI

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/cinematch.git
cd cinematch
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: `scikit-surprise` may require C++ build tools on Windows. If installation fails, install Visual Studio Build Tools).*

### 3. Train the Models
Before running the app, train the AI models and generate the serialized `.pkl` files:
```bash
python main.py --train
```
*This will automatically download the MovieLens dataset, preprocess it, train the Content and Collaborative models, and evaluate RMSE/Precision metrics.*

### 4. Run the Streamlit App
```bash
streamlit run src/app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Evaluation Metrics
During training (`python main.py --train`), the system evaluates the Collaborative Filtering model. Expected performance on the MovieLens small dataset:
- **RMSE**: ~0.89
- **MAE**: ~0.68
- **Precision@10**: ~0.75
- **Recall@10**: ~0.40

---

## ☁️ Deployment (Streamlit Cloud / Render)

1. Ensure `requirements.txt` is updated.
2. Push your code to GitHub.
3. On Streamlit Community Cloud, create a new app and point it to `src/app/streamlit_app.py`.
4. The application will auto-download the dataset and require model training. To make deployment seamless without runtime training, include the `models/` directory in your Git repository or set up a startup script.

---

## 🔮 Future Improvements
- **TMDB API Integration**: Fetch high-quality movie posters for the UI.
- **Deep Learning**: Implement Neural Collaborative Filtering (NCF) using PyTorch/TensorFlow.
- **Cold-Start Handling**: Add user onboarding forms to select initial genres/movies.
- **Vector Database**: Use Pinecone or FAISS for faster Cosine Similarity lookups on millions of movies.

---
*Created for ML Portfolio / Resume Project Showcases.*
