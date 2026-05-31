import pandas as pd

class HybridRecommender:
    def __init__(self, content_recommender, collaborative_recommender):
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender

    def recommend(self, user_id, title, movies_df, ratings_df, content_weight=0.5, collab_weight=0.5, top_n=10):
        """
        Hybrid recommendation:
        1. Get top similar movies based on content (e.g., top 50).
        2. Predict user rating for these movies using Collaborative model.
        3. Combine similarity score and predicted rating to get final score.
        """
        # 1. Content-based candidates
        content_recs = self.content_recommender.recommend(title, top_n=50)
        
        if content_recs.empty:
            # Fallback to collaborative only if title not found
            return self.collaborative_recommender.recommend(user_id, movies_df, ratings_df, top_n=top_n)
            
        # 2. Collaborative predictions on candidates
        hybrid_scores = []
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_movies = user_ratings['movieId'].tolist()

        for _, row in content_recs.iterrows():
            movie_id = row['movieId']
            sim_score = row['similarity_score']
            
            # Penalize or remove already watched movies
            if movie_id in watched_movies:
                continue
                
            pred_rating = self.collaborative_recommender.predict_rating(user_id, movie_id)
            
            # Normalize scores roughly (similarity is 0-1, rating is 0.5-5.0)
            norm_sim = sim_score
            norm_rating = pred_rating / 5.0
            
            final_score = (content_weight * norm_sim) + (collab_weight * norm_rating)
            hybrid_scores.append({
                'movieId': movie_id,
                'title': row['title'],
                'genres': row['genres'],
                'similarity_score': sim_score,
                'predicted_rating': pred_rating,
                'hybrid_score': final_score
            })
            
        hybrid_df = pd.DataFrame(hybrid_scores)
        if hybrid_df.empty:
            return pd.DataFrame()
            
        hybrid_df = hybrid_df.sort_values(by='hybrid_score', ascending=False).head(top_n)
        return hybrid_df
