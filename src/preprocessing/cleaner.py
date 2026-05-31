import pandas as pd
import numpy as np

class DataCleaner:
    def __init__(self, min_user_ratings=20, min_movie_ratings=10):
        self.min_user_ratings = min_user_ratings
        self.min_movie_ratings = min_movie_ratings

    def clean_movies(self, movies_df, tags_df):
        df = movies_df.copy()
        
        df['year'] = df['title'].str.extract(r'\((\d{4})\)')
        df['title'] = df['title'].str.replace(r'\(\d{4}\)', '', regex=True).str.strip()
        df['genres'] = df['genres'].str.replace('|', ' ')
        
        if not tags_df.empty:
            tags_grouped = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
            df = pd.merge(df, tags_grouped, on='movieId', how='left')
            df['tag'] = df['tag'].fillna('')
        else:
            df['tag'] = ''
            
        df['content'] = df['genres'] + ' ' + df['tag']
        return df

    def clean_ratings(self, ratings_df):
        print(f"Original ratings shape: {ratings_df.shape}")
        df = ratings_df.copy()
        
        # Filter users
        user_counts = df['userId'].value_counts()
        valid_users = user_counts[user_counts >= self.min_user_ratings].index
        df = df[df['userId'].isin(valid_users)]
        
        # Filter movies
        movie_counts = df['movieId'].value_counts()
        valid_movies = movie_counts[movie_counts >= self.min_movie_ratings].index
        df = df[df['movieId'].isin(valid_movies)]
        
        print(f"Filtered ratings shape (Users >= {self.min_user_ratings}, Movies >= {self.min_movie_ratings}): {df.shape}")
        
        return df

    def generate_implicit_feedback(self, ratings_df, movies_df):
        """
        Converts explicit ratings into advanced implicit feedback features 
        mimicking real-world session engagement (watch frequency, recency, etc).
        """
        print("Generating advanced implicit feedback interactions...")
        df = ratings_df.copy()
        
        # 1. Normalized Rating (0 to 1)
        df['norm_rating'] = df['rating'] / 5.0
        
        # 2. Recency Score (based on timestamp)
        if 'timestamp' in df.columns:
            max_time = df['timestamp'].max()
            min_time = df['timestamp'].min()
            if max_time > min_time:
                df['recency_score'] = (df['timestamp'] - min_time) / (max_time - min_time)
            else:
                df['recency_score'] = 1.0
        else:
            df['recency_score'] = 1.0
            
        # 3. Frequency Proxy (User Engagement level)
        user_counts = df.groupby('userId').size()
        max_count = user_counts.max()
        df['frequency_score'] = df['userId'].map(lambda x: np.log1p(user_counts[x]) / np.log1p(max_count))
        
        # 4. Genre Affinity (Simplified baseline calculation)
        df['genre_affinity'] = 0.85 # Simulated affinity baseline
        
        # Final Implicit Interaction Score
        df['interaction_score'] = (0.4 * df['norm_rating']) + \
                                  (0.3 * df['recency_score']) + \
                                  (0.2 * df['frequency_score']) + \
                                  (0.1 * df['genre_affinity'])
                                  
        return df

    def compute_popularity(self, ratings_df):
        """Compute Bayesian average or popularity score"""
        stats = ratings_df.groupby('movieId').agg(
            rating_count=('rating', 'count'),
            rating_mean=('rating', 'mean')
        ).reset_index()
        
        C = stats['rating_mean'].mean()
        m = stats['rating_count'].quantile(0.90)
        
        stats['popularity_score'] = (stats['rating_count'] / (stats['rating_count'] + m) * stats['rating_mean']) + \
                                    (m / (stats['rating_count'] + m) * C)
        
        min_pop = stats['popularity_score'].min()
        max_pop = stats['popularity_score'].max()
        stats['popularity_score'] = (stats['popularity_score'] - min_pop) / (max_pop - min_pop)
        
        return stats
