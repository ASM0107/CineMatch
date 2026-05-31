import pandas as pd
import numpy as np

class HybridRecommender:
    def __init__(self, content_recommender, collaborative_recommender, pop_stats):
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        self.pop_stats = pop_stats

    def recommend(self, user_id, title, movies_df, ratings_df, weights=(0.6, 0.25, 0.15), top_n=10):
        """
        Weights: (collaborative_score, content_score, popularity_score)
        """
        w_collab, w_content, w_pop = weights
        
        # 1. Content-based candidates (get more candidates to ensure diversity)
        content_recs = self.content_recommender.recommend(title, top_n=100)
        
        if content_recs.empty:
            # Cold-start / Not found
            return self.collaborative_recommender.recommend(user_id, movies_df, ratings_df, top_n=top_n)
            
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_movies = set(user_ratings['movieId'].tolist())

        hybrid_scores = []
        for _, row in content_recs.iterrows():
            movie_id = row['movieId']
            if movie_id in watched_movies:
                continue
                
            sim_score = row['similarity_score']  # [0, 1]
            
            # Collab Score
            pred_rating = self.collaborative_recommender.predict_rating(user_id, movie_id)
            norm_rating = pred_rating / 5.0  # Normalize to [0, 1] roughly
            
            # Popularity Score
            pop_score = 0.0
            if movie_id in self.pop_stats['movieId'].values:
                pop_score = self.pop_stats[self.pop_stats['movieId'] == movie_id]['popularity_score'].values[0]
            
            final_score = (w_collab * norm_rating) + (w_content * sim_score) + (w_pop * pop_score)
            
            # Basic Explanation
            explanation = f"Matches '{title}' genres/tags."
            if pred_rating > 4.0:
                explanation = f"Highly predicted for you & matches '{title}'."
            if pop_score > 0.8:
                explanation = f"Trending now & matches '{title}'."
            
            hybrid_scores.append({
                'movieId': movie_id,
                'title': row['title'],
                'genres': row['genres'],
                'similarity_score': sim_score,
                'predicted_rating': pred_rating,
                'popularity_score': pop_score,
                'hybrid_score': final_score,
                'explanation': explanation
            })
            
        hybrid_df = pd.DataFrame(hybrid_scores)
        if hybrid_df.empty:
            return pd.DataFrame()
            
        # Sort and select top N
        hybrid_df = hybrid_df.sort_values(by='hybrid_score', ascending=False).head(top_n * 2)
        
        # Diversity balancing: avoid returning movies with the exact same title prefix (like "Harry Potter 1, 2, 3")
        # A simple approach: keep track of prefixes
        final_recs = []
        seen_prefixes = set()
        for _, row in hybrid_df.iterrows():
            prefix = row['title'][:10].lower()
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                final_recs.append(row)
            if len(final_recs) == top_n:
                break
                
        return pd.DataFrame(final_recs)
