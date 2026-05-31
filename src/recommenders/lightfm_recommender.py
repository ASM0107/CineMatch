from lightfm import LightFM
from lightfm.data import Dataset as LFMDataset
from lightfm.evaluation import precision_at_k, auc_score
import joblib
import os
import pandas as pd
import numpy as np

class LightFMRecommender:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.model = LightFM(loss='warp', no_components=100, learning_rate=0.05, random_state=42)
        self.dataset = LFMDataset()
        self.user_id_map = {}
        self.item_id_map = {}
        
    def fit(self, ratings_df, movies_df):
        print("Training LightFM Recommender...")
        
        self.dataset.fit(
            users=ratings_df['userId'].unique(),
            items=movies_df['movieId'].unique()
        )
        
        (interactions, weights) = self.dataset.build_interactions(
            ((row.userId, row.movieId, row.rating) for row in ratings_df.itertuples())
        )
        
        self.user_id_map, _, self.item_id_map, _ = self.dataset.mapping()
        
        self.model.fit(interactions, epochs=20, num_threads=4)
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        joblib.dump(self.model, os.path.join(self.model_dir, 'lightfm_model.pkl'))
        joblib.dump({'user_map': self.user_id_map, 'item_map': self.item_id_map}, 
                    os.path.join(self.model_dir, 'lightfm_mappings.pkl'))
        print("LightFM Recommender trained.")

    def load_model(self):
        model_path = os.path.join(self.model_dir, 'lightfm_model.pkl')
        map_path = os.path.join(self.model_dir, 'lightfm_mappings.pkl')
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            mappings = joblib.load(map_path)
            self.user_id_map = mappings['user_map']
            self.item_id_map = mappings['item_map']
        else:
            raise FileNotFoundError("LightFM model not found. Please train first.")

    def predict_rating(self, user_id, movie_id):
        if user_id not in self.user_id_map or movie_id not in self.item_id_map:
            return 0.0
        u_idx = self.user_id_map[user_id]
        i_idx = self.item_id_map[movie_id]
        # LightFM returns arbitrary scores, need to normalize or just use relatively
        return self.model.predict(np.array([u_idx]), np.array([i_idx]))[0]

    def recommend(self, user_id, movies_df, ratings_df, top_n=10):
        if user_id not in self.user_id_map:
            return pd.DataFrame()
            
        u_idx = self.user_id_map[user_id]
        
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_movie_ids = user_ratings['movieId'].tolist()
        
        all_movies = [m for m in movies_df['movieId'].unique() if m in self.item_id_map]
        unseen_movies = [m for m in all_movies if m not in watched_movie_ids]
        
        i_indices = np.array([self.item_id_map[m] for m in unseen_movies])
        u_indices = np.array([u_idx] * len(i_indices))
        
        scores = self.model.predict(u_indices, i_indices)
        
        top_items_idx = np.argsort(-scores)[:top_n]
        top_movie_ids = [unseen_movies[i] for i in top_items_idx]
        top_scores = [scores[i] for i in top_items_idx]
        
        rec_df = pd.DataFrame({'movieId': top_movie_ids, 'predicted_rating': top_scores})
        return pd.merge(rec_df, movies_df, on='movieId', how='left')
