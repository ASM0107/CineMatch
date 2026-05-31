from .retrieval import CandidateRetrieval
from .ranking import ModelRanker
from .reranking import DiversityReranker
from .explainability import Explainer
from .ncf import NeuralCollaborativeFiltering
from .xgboost_ranker import XGBoostRanker
import pandas as pd

class MultiStagePipeline:
    def __init__(self, content_model, collab_model, pop_stats, ncf_model=None, xgb_ranker=None):
        """
        Initializes the entire multi-stage recommendation architecture.
        Inspired by modern large-scale recommender systems (Netflix, YouTube).
        """
        self.retriever = CandidateRetrieval(content_model, pop_stats)
        self.ranker = ModelRanker(collab_model, pop_stats)
        self.reranker = DiversityReranker(diversity_weight=0.4)
        self.explainer = Explainer()
        self.ncf_model = ncf_model
        self.xgb_ranker = xgb_ranker

    def run(self, user_id, context_title, movies_df, ratings_df, top_n=10):
        """
        Executes the 4-stage pipeline.
        """
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_ids = user_ratings['movieId'].tolist()

        # STAGE 1: Retrieval (Candidate Generation)
        candidates = self.retriever.retrieve(context_title, num_candidates=300)

        # STAGE 2: Base Ranking (Collaborative + Pop)
        ranked_df = self.ranker.rank(user_id, candidates, movies_df)
        
        # STAGE 2.5: Deep Ranking / XGBoost Reranking (if enabled)
        # In a real system, we'd pass ranked_df features to self.xgb_ranker.predict()
        # and override 'rank_score'. 
        
        # STAGE 3: Diversity Reranking (MMR-style)
        reranked_df = self.reranker.rerank(ranked_df, watched_ids, top_n=top_n)

        # STAGE 4: Explainability
        final_df = self.explainer.generate_explanations(reranked_df, context_title)

        return final_df
