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
        
        if not tags_df.empty and 'tag' in tags_df.columns:
            tags_grouped = tags_df.dropna(subset=['tag']).groupby('movieId')['tag'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
            df = pd.merge(df, tags_grouped, on='movieId', how='left')
            df['tag'] = df['tag'].fillna('')
        else:
            df['tag'] = ''
            
        df['content'] = df['genres'] + ' ' + df['tag']
        return df

    def clean_ratings(self, ratings_df):
        print(f"Original ratings shape: {ratings_df.shape}")
        df = ratings_df.copy()
        
        user_counts = df['userId'].value_counts()
        valid_users = user_counts[user_counts >= self.min_user_ratings].index
        df = df[df['userId'].isin(valid_users)]
        
        movie_counts = df['movieId'].value_counts()
        valid_movies = movie_counts[movie_counts >= self.min_movie_ratings].index
        df = df[df['movieId'].isin(valid_movies)]
        
        print(f"Filtered ratings shape: {df.shape}")
        return df

    def generate_implicit_feedback(self, ratings_df, movies_df, decay_lambda=0.005):
        """
        Advanced Implicit Feedback with Temporal Decay Modeling.
        """
        print("Generating advanced implicit feedback interactions...")
        df = ratings_df.copy()
        
        df['norm_rating'] = df['rating'] / 5.0
        
        if 'timestamp' in df.columns:
            # Temporal Modeling: Decay function weight = exp(-lambda * days_since_interaction)
            max_time = df['timestamp'].max()
            days_since = (max_time - df['timestamp']) / (60 * 60 * 24)
            df['temporal_weight'] = np.exp(-decay_lambda * days_since)
            
            min_time = df['timestamp'].min()
            if max_time > min_time:
                df['recency_score'] = (df['timestamp'] - min_time) / (max_time - min_time)
            else:
                df['recency_score'] = 1.0
        else:
            df['temporal_weight'] = 1.0
            df['recency_score'] = 1.0
            
        user_counts = df.groupby('userId').size()
        max_count = user_counts.max()
        df['frequency_score'] = df['userId'].map(lambda x: np.log1p(user_counts[x]) / np.log1p(max_count))
        
        df['genre_affinity'] = 0.85 
        
        # Weighted interaction score including temporal weight
        df['interaction_score'] = ((0.4 * df['norm_rating']) + 
                                  (0.3 * df['recency_score']) + 
                                  (0.2 * df['frequency_score']) + 
                                  (0.1 * df['genre_affinity'])) * df['temporal_weight']
                                  
        return df

    def compute_popularity(self, ratings_df):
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
