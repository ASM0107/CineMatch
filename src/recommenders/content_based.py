import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import joblib
import os
import scipy.sparse as sp

class ContentBasedRecommender:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
        self.tfidf_matrix = None
        self.df = None
        self.indices = None

    def fit(self, movies_df):
        print("Training Content-Based Recommender...")
        self.df = movies_df.copy().reset_index(drop=True)
        self.df['content'] = self.df['content'].fillna('')
        
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['content'])
        self.indices = pd.Series(self.df.index, index=self.df['title']).drop_duplicates()
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            
        sp.save_npz(os.path.join(self.model_dir, 'tfidf_matrix.npz'), self.tfidf_matrix)
        print("Content-Based Recommender trained.")

    def load_model(self, movies_df):
        self.df = movies_df.copy().reset_index(drop=True)
        self.indices = pd.Series(self.df.index, index=self.df['title']).drop_duplicates()
        model_path = os.path.join(self.model_dir, 'tfidf_matrix.npz')
        if os.path.exists(model_path):
            self.tfidf_matrix = sp.load_npz(model_path)
        else:
            self.fit(movies_df)

    def recommend(self, title, top_n=10):
        if title not in self.indices:
            return pd.DataFrame()

        idx = self.indices[title]
        if type(idx) is pd.Series:
            idx = idx.iloc[0]

        # Use linear_kernel for faster cosine similarity on TF-IDF (since vectors are normalized)
        cosine_sim_vector = linear_kernel(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        
        sim_scores = list(enumerate(cosine_sim_vector))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        
        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]
        
        recs = self.df.iloc[movie_indices].copy()
        recs['similarity_score'] = scores
        return recs
