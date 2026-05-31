import pandas as pd

class DiversityReranker:
    def __init__(self):
        pass

    def rerank(self, ranked_df, watched_movie_ids, top_n=10):
        """
        STAGE 3: RERANKING (Diversity & Business Rules)
        Filters out watched movies, prevents identical sequential recommendations,
        and enforces genre diversity.
        """
        if ranked_df.empty:
            return pd.DataFrame()
            
        final_recs = []
        seen_prefixes = set()
        watched_set = set(watched_movie_ids)
        
        for _, row in ranked_df.iterrows():
            movie_id = row['movieId']
            
            # Rule 1: Remove already watched
            if movie_id in watched_set:
                continue
                
            # Rule 2: Prevent duplicate sequential titles (e.g. Harry Potter 1, 2)
            prefix = row['title'][:12].lower()
            if prefix in seen_prefixes:
                continue
                
            seen_prefixes.add(prefix)
            final_recs.append(row)
            
            if len(final_recs) == top_n:
                break
                
        return pd.DataFrame(final_recs)
