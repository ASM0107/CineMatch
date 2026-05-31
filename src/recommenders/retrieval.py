import pandas as pd
import numpy as np

class CandidateRetrieval:
    def __init__(self, content_model, pop_stats):
        self.content_model = content_model
        self.pop_stats = pop_stats

    def retrieve(self, title, num_candidates=200):
        """
        STAGE 1: CANDIDATE GENERATION
        Retrieves a large pool of potential candidates using fast, scalable methods.
        Combines semantic similarities (content-based) and top popularity fallbacks.
        """
        candidates = set()
        
        # 1. Content Similarity Retrieval (KNN on TF-IDF space)
        content_recs = self.content_model.recommend(title, top_n=num_candidates)
        if not content_recs.empty:
            candidates.update(content_recs['movieId'].tolist())
            
        # 2. Trending / Popularity Fallback (ensures robust cold-start)
        if len(candidates) < num_candidates:
            top_pop = self.pop_stats.sort_values(by='popularity_score', ascending=False).head(num_candidates)
            candidates.update(top_pop['movieId'].tolist())
            
        return list(candidates)
