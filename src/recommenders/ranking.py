import pandas as pd

class ModelRanker:
    def __init__(self, collab_model, pop_stats):
        self.collab_model = collab_model
        self.pop_stats = pop_stats

    def rank(self, user_id, candidates, movies_df, weights=(0.7, 0.3)):
        """
        STAGE 2: RANKING
        Applies heavy ML models (e.g., Matrix Factorization / Deep Learning)
        to precisely score the retrieved candidate pool.
        """
        w_collab, w_pop = weights
        scored_candidates = []
        
        for movie_id in candidates:
            # Predict user affinity
            pred_rating = self.collab_model.predict_rating(user_id, movie_id)
            norm_rating = pred_rating / 5.0
            
            # Fetch popularity
            pop_score = 0.0
            if movie_id in self.pop_stats['movieId'].values:
                pop_score = self.pop_stats[self.pop_stats['movieId'] == movie_id]['popularity_score'].values[0]
                
            # Combine signals for base ranking
            final_score = (w_collab * norm_rating) + (w_pop * pop_score)
            
            scored_candidates.append({
                'movieId': movie_id,
                'predicted_rating': pred_rating,
                'popularity_score': pop_score,
                'rank_score': final_score
            })
            
        ranked_df = pd.DataFrame(scored_candidates)
        ranked_df = ranked_df.sort_values(by='rank_score', ascending=False)
        
        # Merge metadata
        ranked_df = pd.merge(ranked_df, movies_df, on='movieId', how='left')
        return ranked_df
