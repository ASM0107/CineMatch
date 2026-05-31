import pandas as pd
import numpy as np

class DiversityReranker:
    def __init__(self, diversity_weight=0.3):
        self.diversity_weight = diversity_weight

    def rerank(self, ranked_df, watched_movie_ids, top_n=10):
        """
        STAGE 3: RERANKING (Diversity & Novelty Optimization)
        Implements a simplified Maximal Marginal Relevance (MMR) approach.
        """
        if ranked_df.empty:
            return pd.DataFrame()
            
        watched_set = set(watched_movie_ids)
        candidates = []
        
        # Initial Filtering
        for _, row in ranked_df.iterrows():
            if row['movieId'] not in watched_set:
                candidates.append(row)
                
        if not candidates:
            return pd.DataFrame()
            
        candidates_df = pd.DataFrame(candidates)
        
        # Greedy MMR-like selection
        final_recs = []
        seen_genres = set()
        seen_prefixes = set()
        
        while len(final_recs) < top_n and not candidates_df.empty:
            # Sort by rank score
            candidates_df = candidates_df.sort_values(by='rank_score', ascending=False)
            
            best_idx = None
            best_score = -float('inf')
            
            for idx, row in candidates_df.iterrows():
                prefix = row['title'][:10].lower()
                genres = set(row['genres'].split())
                
                penalty = 0.0
                if prefix in seen_prefixes:
                    penalty += 0.5  # Heavy penalty for identical franchises
                
                # Penalize if we already have these genres over-represented
                genre_overlap = len(genres.intersection(seen_genres))
                penalty += (genre_overlap * 0.1) * self.diversity_weight
                
                adjusted_score = row['rank_score'] - penalty
                
                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_idx = idx
                    
            if best_idx is not None:
                selected_row = candidates_df.loc[best_idx]
                final_recs.append(selected_row)
                
                seen_prefixes.add(selected_row['title'][:10].lower())
                seen_genres.update(selected_row['genres'].split())
                
                candidates_df = candidates_df.drop(best_idx)
            else:
                break
                
        return pd.DataFrame(final_recs)
