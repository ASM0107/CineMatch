import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

class ContentBasedRecommender:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.cosine_sim = None
        self.df = None
        self.indices = None

    def fit(self, movies_df):
        print("Training Content-Based Recommender...")
        self.df = movies_df.copy()
        self.df['content'] = self.df['content'].fillna('')
        
        tfidf_matrix = self.vectorizer.fit_transform(self.df['content'])
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        self.indices = pd.Series(self.df.index, index=self.df['title']).drop_duplicates()
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            
        # We don't necessarily need to save the entire similarity matrix to disk 
        # for a small dataset, but saving the fit state is good practice.
        joblib.dump(self.cosine_sim, os.path.join(self.model_dir, 'cosine_sim.pkl'))
        print("Content-Based Recommender trained.")

    def load_model(self, movies_df):
        self.df = movies_df.copy()
        self.indices = pd.Series(self.df.index, index=self.df['title']).drop_duplicates()
        model_path = os.path.join(self.model_dir, 'cosine_sim.pkl')
        if os.path.exists(model_path):
            self.cosine_sim = joblib.load(model_path)
        else:
            self.fit(movies_df)

    def recommend(self, title, top_n=10):
        if title not in self.indices:
            return pd.DataFrame()

        idx = self.indices[title]
        
        # Handle cases where multiple movies have the same title
        if type(idx) is pd.Series:
            idx = idx.iloc[0]

        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        
        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]
        
        recs = self.df.iloc[movie_indices].copy()
        recs['similarity_score'] = scores
        return recs
