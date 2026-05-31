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
        
        if 'timestamp' in df.columns:
            df = df.drop(columns=['timestamp'])
        return df

    def compute_popularity(self, ratings_df):
        """Compute Bayesian average or popularity score"""
        stats = ratings_df.groupby('movieId').agg(
            rating_count=('rating', 'count'),
            rating_mean=('rating', 'mean')
        ).reset_index()
        
        C = stats['rating_mean'].mean()
        m = stats['rating_count'].quantile(0.90)
        
        # IMDB weighted rating formula
        stats['popularity_score'] = (stats['rating_count'] / (stats['rating_count'] + m) * stats['rating_mean']) + \
                                    (m / (stats['rating_count'] + m) * C)
        
        # Normalize between 0 and 1
        min_pop = stats['popularity_score'].min()
        max_pop = stats['popularity_score'].max()
        stats['popularity_score'] = (stats['popularity_score'] - min_pop) / (max_pop - min_pop)
        
        return stats
